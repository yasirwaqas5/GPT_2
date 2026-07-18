"""Training loop and evaluation for the Mini GPT-2 project (notebook Section 7).

A single :func:`train_model` function drives the main run *and* every ablation
in Part C, so every comparison is apples-to-apples. It tracks, per logging step:

* train/val loss, learning rate
* seconds/iteration and tokens/second (throughput)
* per-layer gradient norms
* activation norms at embedding / attention-output / MLP-output / layernorm
  (block 0 only)

Compared to the notebook, ``device``, ``weight_decay`` and ``grad_clip`` are
explicit arguments (they were globals / hard-coded constants) and optional
``start_iter`` / ``optimizer_state`` arguments enable ``train.py --resume``.
Defaults reproduce the notebook's behavior exactly.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, Optional, Tuple

import torch

from logging_utils import get_logger


@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    get_batch_fn: Callable[[str, int, int], Tuple[torch.Tensor, torch.Tensor]],
    block_size: int,
    batch_size: int,
    eval_iters: int = 50,
) -> Dict[str, float]:
    """Estimate mean train/val loss over ``eval_iters`` random batches."""
    out: Dict[str, float] = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch_fn(split, block_size, batch_size)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train_model(
    model: torch.nn.Module,
    get_batch_fn: Callable[[str, int, int], Tuple[torch.Tensor, torch.Tensor]],
    block_size: int,
    batch_size: int,
    max_iters: int,
    device: str,
    max_lr: float = 3e-4,
    warmup_iters: int = 100,
    eval_interval: int = 100,
    eval_iters: int = 50,
    weight_decay: float = 0.1,
    grad_clip: float = 1.0,
    track_diagnostics: bool = True,
    tag: str = "run",
    start_iter: int = 0,
    optimizer_state: Optional[dict] = None,
    on_eval: Optional[Callable[[int, Dict[str, float], torch.nn.Module, torch.optim.Optimizer], None]] = None,
) -> Dict:
    """Train ``model`` and return a report of metrics + diagnostics.

    Args:
        model: The model to train (already on ``device``).
        get_batch_fn: Closure returning ``(x, y)`` batches for a split.
        block_size: Context length.
        batch_size: Batch size.
        max_iters: Total number of iterations to train up to.
        device: ``"cuda"`` or ``"cpu"``.
        max_lr: Peak learning rate (cosine schedule with linear warmup).
        warmup_iters: Linear warmup length.
        eval_interval: Steps between evaluation / logging.
        eval_iters: Batches per loss estimate.
        weight_decay: AdamW weight decay.
        grad_clip: Gradient-norm clip value.
        track_diagnostics: If ``True``, record gradient norms + activations.
        tag: Short label used in log lines and the returned report.
        start_iter: Iteration to resume from (for ``--resume``).
        optimizer_state: Optional AdamW state dict to restore (for ``--resume``).
        on_eval: Optional callback ``(it, losses, model, optimizer)`` invoked at
            each evaluation step (used for ``latest.pt`` / ``best.pt`` saving).
            ``None`` reproduces Phase 1 behavior exactly.

    Returns:
        A report dict with ``history``, ``grad_norms``, ``activations``,
        ``gpu_stats``, ``tag``, ``optimizer`` and ``final_iter``.
    """
    log = get_logger()
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=weight_decay)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    min_lr = max_lr / 10

    def get_lr(it: int) -> float:
        if it < warmup_iters:
            return max_lr * (it + 1) / warmup_iters
        if it > max_iters:
            return min_lr
        decay = (it - warmup_iters) / max(1, (max_iters - warmup_iters))
        return min_lr + 0.5 * (1 + math.cos(math.pi * decay)) * (max_lr - min_lr)

    history = []  # (iter, train_loss, val_loss, lr, sec_per_iter, tokens_per_sec)
    grad_norm_history = []  # (iter, [per-layer grad norms])
    activation_history = []  # (iter, {embedding, attention_output, mlp_output, layernorm_output})

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    tokens_seen_window = 0
    last_iter = start_iter
    try:
        for it in range(start_iter, max_iters):
            last_iter = it
            lr = get_lr(it)
            for g in optimizer.param_groups:
                g["lr"] = lr

            xb, yb = get_batch_fn("train", block_size, batch_size)
            logits, loss = model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            if track_diagnostics:
                layer_norms = []
                for block in model.blocks:
                    sq = sum((p.grad.norm() ** 2) for p in block.parameters() if p.grad is not None)
                    layer_norms.append(float(sq ** 0.5))
                if it % eval_interval == 0:
                    grad_norm_history.append((it, layer_norms))

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tokens_seen_window += xb.numel()

            if it % eval_interval == 0 or it == max_iters - 1:
                elapsed = time.time() - t0
                sec_per_iter = elapsed / max(1, (it if it > 0 else 1))
                tok_per_sec = tokens_seen_window / max(elapsed, 1e-6) if it > 0 else 0.0
                losses = estimate_loss(model, get_batch_fn, block_size, batch_size, eval_iters)
                history.append((it, losses["train"], losses["val"], lr, sec_per_iter, tok_per_sec))
                log.info(
                    f"[{tag}] step {it:5d} | train {losses['train']:.4f} | "
                    f"val {losses['val']:.4f} | lr {lr:.2e} | "
                    f"{sec_per_iter*1000:.1f} ms/it | {tok_per_sec:,.0f} tok/s"
                )

                if track_diagnostics:
                    _, _, acts = model(xb, yb, return_activations=True)
                    activation_history.append((it, acts))

                if on_eval is not None:
                    on_eval(it, losses, model, optimizer)
    except KeyboardInterrupt:
        # Graceful stop: return what we have so the caller can finalize
        # checkpoints and reports, then resume later with --resume.
        log.warning(f"[{tag}] interrupted at step {last_iter}; finalizing so the run can be resumed")

    gpu_stats: Dict[str, float] = {}
    if device == "cuda":
        gpu_stats = dict(
            allocated_mb=torch.cuda.memory_allocated() / 1e6,
            reserved_mb=torch.cuda.memory_reserved() / 1e6,
            peak_mb=torch.cuda.max_memory_allocated() / 1e6,
        )

    return dict(
        history=history,
        grad_norms=grad_norm_history,
        activations=activation_history,
        gpu_stats=gpu_stats,
        tag=tag,
        optimizer=optimizer,
        final_iter=last_iter,
    )

"""Shared utilities for the Mini GPT-2 project.

Covers the pieces of the notebook that are not model / training logic:

* device + seed setup (Section 1)
* dataset loading (Section 2) -- local only, no silent downloads
* batching (Section 3)
* parameter accounting (Section 6)
* all plotting / visualization helpers (Sections 10-13, 15)
* small JSON report I/O helpers
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")  # headless-safe: we only ever save figures to disk.
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from config import DEFAULT_DATASET, SEED  # noqa: E402


# --------------------------------------------------------------------------- #
# Setup (notebook Section 1)
# --------------------------------------------------------------------------- #
def configure_console() -> None:
    """Make stdout/stderr UTF-8 tolerant (Windows consoles default to cp1252).

    Generated samples can contain arbitrary Unicode from the BPE vocabulary; the
    notebook ran on a UTF-8 console, so we match that here instead of letting
    ``print`` raise ``UnicodeEncodeError`` on Windows. A no-op where the stream
    already handles UTF-8.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def set_seed(seed: int = SEED) -> None:
    """Seed every RNG for deterministic runs.

    ``torch.manual_seed(seed)`` reproduces the notebook exactly (it governs
    ``get_batch``'s sampling and weight init). Seeding ``random``/``numpy`` and
    the CUDA generators, plus the cuDNN determinism flags, is purely additive
    hardening -- those RNGs aren't used by the training loop, so CPU numerics
    are unchanged.
    """
    import os
    import random

    import numpy as np

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> str:
    """Return ``"cuda"`` if a GPU is available, else ``"cpu"``."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)
    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    return device


# --------------------------------------------------------------------------- #
# Dataset (notebook Section 2)
# --------------------------------------------------------------------------- #
def load_dataset(path: str | Path = DEFAULT_DATASET) -> str:
    """Load the training corpus from a local file.

    Unlike the notebook, this never downloads anything: experiments stay
    reproducible and free of hidden external dependencies.

    Args:
        path: Path to the dataset text file.

    Returns:
        The full corpus as a string.

    Raises:
        FileNotFoundError: With clear instructions if the file is missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            f"Place your training text at this location "
            f"(e.g. datasets/tinyshakespeare.txt) and try again.\n"
            f"The training pipeline never downloads data automatically."
        )
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    print(f"Dataset length: {len(text):,} characters")
    return text


# --------------------------------------------------------------------------- #
# Batching (notebook Section 3)
# --------------------------------------------------------------------------- #
def make_get_batch(
    train_d: torch.Tensor,
    val_d: torch.Tensor,
    device: str,
) -> Callable[[str, int, int], Tuple[torch.Tensor, torch.Tensor]]:
    """Build a ``get_batch(split, block_size, batch_size)`` closure."""

    def get_batch(split: str, block_size: int, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        d = train_d if split == "train" else val_d
        ix = torch.randint(len(d) - block_size, (batch_size,))
        x = torch.stack([d[i : i + block_size] for i in ix])
        y = torch.stack([d[i + 1 : i + 1 + block_size] for i in ix])
        return x.to(device), y.to(device)

    return get_batch


# --------------------------------------------------------------------------- #
# Parameter accounting (notebook Section 6)
# --------------------------------------------------------------------------- #
def count_params_breakdown(model: torch.nn.Module) -> Dict[str, int]:
    """Break a model's parameters down by component.

    Weight tying means total != naive per-module sum, so we dedupe by
    parameter identity.
    """
    seen = set()
    total = trainable = embed = attn = mlp = other = 0
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
        lname = name.lower()
        if "token_emb" in lname or "pos_emb" in lname or "lm_head" in lname:
            embed += n
        elif "attn" in lname:
            attn += n
        elif ".ff." in lname or lname.startswith("ff"):
            mlp += n
        else:
            other += n
    return dict(total=total, trainable=trainable, embed=embed, attn=attn, mlp=mlp, other=other)


def print_breakdown(name: str, b: Dict[str, int]) -> None:
    """Pretty-print a parameter breakdown produced by :func:`count_params_breakdown`."""
    print(f"--- {name} ---")
    print(f"Total parameters:     {b['total']:>12,}")
    print(f"Trainable parameters: {b['trainable']:>12,}")
    for k in ["embed", "attn", "mlp"]:
        pct = 100 * b[k] / b["total"]
        print(f"{k.capitalize():<10}: {b[k]:>12,}  ({pct:5.1f}%)")
    print()


# --------------------------------------------------------------------------- #
# Report I/O
# --------------------------------------------------------------------------- #
def load_report(path: str | Path) -> Dict:
    """Load a metrics report (written by :func:`tracking.write_json`) from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Plots (notebook Sections 10-13)
# --------------------------------------------------------------------------- #
def plot_loss_lr(history: List, title: str, save_path: str | Path) -> None:
    """Loss curve + learning-rate schedule (Section 10)."""
    steps = [h[0] for h in history]
    tloss = [h[1] for h in history]
    vloss = [h[2] for h in history]
    lrs = [h[3] for h in history]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(steps, tloss, label="train loss", color="tab:blue")
    ax1.plot(steps, vloss, label="val loss", color="tab:orange")
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("loss")
    ax1.legend(loc="upper right")

    ax2 = ax1.twinx()
    ax2.plot(steps, lrs, label="learning rate", color="tab:green", linestyle="--", alpha=0.6)
    ax2.set_ylabel("learning rate")
    ax2.legend(loc="upper center")

    plt.title(f"Loss & LR schedule \u2014 {title}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_grad_norms(grad_norms: List, title: str, save_path: str | Path) -> None:
    """Per-layer gradient norms over training (Section 11)."""
    gn_steps = [g[0] for g in grad_norms]
    n_layers_logged = len(grad_norms[0][1])

    fig = plt.figure(figsize=(9, 5))
    for layer_idx in range(n_layers_logged):
        vals = [g[1][layer_idx] for g in grad_norms]
        plt.plot(gn_steps, vals, label=f"layer {layer_idx}")
    plt.xlabel("iteration")
    plt.ylabel("gradient norm")
    plt.title(f"Per-layer gradient norms \u2014 {title}")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_activations(activations: List, title: str, save_path: str | Path) -> None:
    """Activation-norm statistics for block 0 over training (Section 12)."""
    act_steps = [a[0] for a in activations]
    keys = ["embedding", "attention_output", "mlp_output", "layernorm_output"]

    fig = plt.figure(figsize=(9, 5))
    for k in keys:
        vals = [a[1][k] for a in activations]
        plt.plot(act_steps, vals, label=k, marker="o", markersize=3)
    plt.xlabel("iteration")
    plt.ylabel("mean activation norm")
    plt.title(f"Activation statistics (block 0) \u2014 {title}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_attention_maps(
    att_weights: torch.Tensor,
    tokens: List[str],
    save_path: str | Path,
    layer_idx: int = 0,
) -> None:
    """Attention heatmaps for the first few heads of a layer (Section 13)."""
    n_show = min(4, att_weights.shape[0])
    fig, axes = plt.subplots(1, n_show, figsize=(4 * n_show, 4))
    if n_show == 1:
        axes = [axes]
    for h in range(n_show):
        ax = axes[h]
        ax.imshow(att_weights[h].cpu().numpy(), cmap="viridis")
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90, fontsize=8)
        ax.set_yticks(range(len(tokens)))
        ax.set_yticklabels(tokens, fontsize=8)
        ax.set_title(f"Head {h}, Layer {layer_idx}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_ablation_val_loss(results: Dict[str, Dict], title: str, save_path: str | Path) -> None:
    """Overlay validation-loss curves for a set of ablation variants.

    Used by the positional-encoding and activation-function ablations
    (Sections 15a / 15b).
    """
    fig = plt.figure(figsize=(8, 5))
    for label, r in results.items():
        steps = [h[0] for h in r["history"]]
        vloss = [h[2] for h in r["history"]]
        plt.plot(steps, vloss, label=label, marker="o", markersize=3)
    plt.xlabel("iteration")
    plt.ylabel("val loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_scaling(scale_results: Dict[str, Dict], ablation_iters: int, save_path: str | Path) -> None:
    """Scaling-law style plot: params-vs-loss and per-preset wall time (Section 15d)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    names = list(scale_results.keys())
    params_list = [scale_results[n]["params"] / 1e6 for n in names]
    final_losses = [scale_results[n]["result"]["history"][-1][2] for n in names]
    times_list = [scale_results[n]["wall_time"] for n in names]

    axes[0].plot(params_list, final_losses, marker="o")
    for i, n in enumerate(names):
        axes[0].annotate(n, (params_list[i], final_losses[i]))
    axes[0].set_xlabel("parameters (M)")
    axes[0].set_ylabel("final val loss")
    axes[0].set_title("Scaling law: params vs loss")

    axes[1].bar(names, times_list, color="tab:orange")
    axes[1].set_ylabel("wall time (s)")
    axes[1].set_title(f"Training time for {ablation_iters} iterations")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)

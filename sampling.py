"""Decoding / sampling strategies for inference (Phase 3, Part 1).

Reusable, composable logit processors plus a single autoregressive loop shared
by :mod:`generate` and the Streamlit app. Four strategies are supported:

* ``greedy``      -- deterministic argmax
* ``top_k``       -- temperature + top-k truncation + sampling
* ``top_p``       -- temperature + nucleus (top-p) truncation + sampling
* ``temperature`` -- pure temperature sampling (no truncation)

The model's own :meth:`MiniGPT.generate` is intentionally left untouched
(notebook parity); this module is the *extended* inference surface. The
``top_k`` path here reproduces ``MiniGPT.generate`` exactly given the same seed,
so existing generation behavior is preserved.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn.functional as F

# Strategy identifiers (importable so callers avoid magic strings).
GREEDY = "greedy"
TOP_K = "top_k"
TOP_P = "top_p"
TEMPERATURE = "temperature"
STRATEGIES: List[str] = [GREEDY, TOP_K, TOP_P, TEMPERATURE]

# Human-readable labels for UI.
STRATEGY_LABELS = {
    GREEDY: "Greedy Search",
    TOP_K: "Top-K Sampling",
    TOP_P: "Top-P (Nucleus) Sampling",
    TEMPERATURE: "Temperature Sampling",
}


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale logits by ``temperature`` (higher = flatter / more random)."""
    if temperature is None or temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    return logits / temperature


def top_k_filter(logits: torch.Tensor, k: Optional[int]) -> torch.Tensor:
    """Mask all but the ``k`` highest-probability logits with ``-inf``."""
    if k is None or k <= 0 or k >= logits.size(-1):
        return logits
    values, _ = torch.topk(logits, k)
    threshold = values[..., -1, None]
    return logits.masked_fill(logits < threshold, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: Optional[float]) -> torch.Tensor:
    """Nucleus filtering: keep the smallest set whose cumulative prob >= ``p``."""
    if p is None or p >= 1.0 or p <= 0.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    # Remove tokens once cumulative probability exceeds p, but always keep the
    # first (highest-probability) token.
    remove_sorted = cumulative > p
    remove_sorted[..., 1:] = remove_sorted[..., :-1].clone()
    remove_sorted[..., 0] = False
    remove = remove_sorted.scatter(-1, sorted_idx, remove_sorted)
    return logits.masked_fill(remove, float("-inf"))


def sample_next(
    logits: torch.Tensor,
    strategy: str = TOP_K,
    temperature: float = 0.8,
    top_k: Optional[int] = 50,
    top_p: Optional[float] = 0.9,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Pick the next token id from ``logits`` (shape ``(B, vocab)``).

    Greedy is deterministic; the other strategies sample from the (optionally
    truncated) softmax distribution.
    """
    if strategy == GREEDY:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = apply_temperature(logits, temperature)
    if strategy == TOP_K:
        logits = top_k_filter(logits, top_k)
    elif strategy == TOP_P:
        logits = top_p_filter(logits, top_p)
    elif strategy != TEMPERATURE:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate_sequence(
    model: torch.nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    strategy: str = TOP_K,
    temperature: float = 0.8,
    top_k: Optional[int] = 50,
    top_p: Optional[float] = 0.9,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Autoregressively extend ``idx`` by ``max_new_tokens`` tokens.

    Mirrors ``MiniGPT.generate``'s loop but with a pluggable sampling step, so a
    single implementation covers every strategy without duplication.
    """
    was_training = model.training
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        idx_next = sample_next(logits, strategy, temperature, top_k, top_p, generator)
        idx = torch.cat((idx, idx_next), dim=1)
    if was_training:
        model.train()
    return idx


def is_deterministic(strategy: str) -> bool:
    """Whether a strategy yields the same output every time (ignoring seed)."""
    return strategy == GREEDY

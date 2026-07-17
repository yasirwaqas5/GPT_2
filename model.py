"""Mini GPT-2 model architecture (notebook Section 5).

The architecture is fully parametrized so that the Part C ablations (positional
encoding, activation function) reuse this exact code instead of duplicating a
second implementation -- same architecture, different flags, which is what makes
the comparisons fair.

* ``pos_type``: ``"learned"`` (GPT-2 default) / ``"sinusoidal"`` (original
  Transformer paper) / ``"rope"``
* ``activation``: ``"gelu"`` (GPT-2 default) / ``"relu"`` / ``"silu"``

NOTE: The numerics here are a 1:1 port of the notebook. Do not "optimize" them.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import functional as F


def sinusoidal_table(block_size: int, n_embd: int) -> torch.Tensor:
    """Build the fixed sinusoidal positional-encoding table."""
    pe = torch.zeros(block_size, n_embd)
    position = torch.arange(0, block_size).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, n_embd, 2).float() * (-math.log(10000.0) / n_embd))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension by half (helper for RoPE)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    T: int,
    head_size: int,
    device: torch.device | str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary positional embeddings to query and key tensors."""
    theta = 10000 ** (-torch.arange(0, head_size, 2, device=device).float() / head_size)
    pos = torch.arange(T, device=device).float()
    freqs = torch.outer(pos, theta)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos, sin = emb.cos(), emb.sin()
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional RoPE."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float,
        use_rope: bool = False,
    ) -> None:
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_size = n_embd // n_head
        self.use_rope = use_rope
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        if self.use_rope:
            q, k = apply_rope(q, k, T, self.head_size, x.device)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_size))
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.proj(out))
        return (out, att) if return_attn else out


class FeedForward(nn.Module):
    """Position-wise feed-forward network with a selectable activation."""

    ACTS = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}

    def __init__(self, n_embd: int, dropout: float, activation: str = "gelu") -> None:
        super().__init__()
        act = self.ACTS[activation]()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            act,
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Pre-LayerNorm transformer block (attention + MLP with residuals)."""

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        block_size: int,
        dropout: float,
        use_rope: bool = False,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout, use_rope)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = FeedForward(n_embd, dropout, activation)

    def forward(self, x: torch.Tensor, activations: Optional[Dict[str, float]] = None) -> torch.Tensor:
        attn_out = self.attn(self.ln1(x))
        if activations is not None:
            activations["attention_output"] = attn_out.detach().norm(dim=-1).mean().item()
        x = x + attn_out
        ln2_out = self.ln2(x)
        if activations is not None:
            activations["layernorm_output"] = ln2_out.detach().norm(dim=-1).mean().item()
        ff_out = self.ff(ln2_out)
        if activations is not None:
            activations["mlp_output"] = ff_out.detach().norm(dim=-1).mean().item()
        x = x + ff_out
        return x


class MiniGPT(nn.Module):
    """A small, fully-parametrized GPT-2-style decoder-only transformer."""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int,
        n_head: int,
        n_layer: int,
        block_size: int,
        dropout: float,
        pos_type: str = "learned",
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.pos_type = pos_type
        use_rope = pos_type == "rope"

        self.token_emb = nn.Embedding(vocab_size, n_embd)
        if pos_type == "learned":
            self.pos_emb = nn.Embedding(block_size, n_embd)
        elif pos_type == "sinusoidal":
            self.register_buffer("pos_emb_table", sinusoidal_table(block_size, n_embd))
            self.pos_emb = None
        else:
            self.pos_emb = None

        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, block_size, dropout, use_rope, activation) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.token_emb.weight = self.lm_head.weight  # weight tying
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_activations: bool = False,
    ):
        B, T = idx.shape
        tok = self.token_emb(idx)
        activations: Optional[Dict[str, float]] = {} if return_activations else None
        if activations is not None:
            activations["embedding"] = tok.detach().norm(dim=-1).mean().item()

        if self.pos_type == "learned":
            x = tok + self.pos_emb(torch.arange(T, device=idx.device))
        elif self.pos_type == "sinusoidal":
            x = tok + self.pos_emb_table[:T].unsqueeze(0)
        else:
            x = tok
        x = self.drop(x)

        for i, block in enumerate(self.blocks):
            x = block(x, activations if (activations is not None and i == 0) else None)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return (logits, loss, activations) if return_activations else (logits, loss)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: Optional[int] = 50,
    ) -> torch.Tensor:
        """Autoregressively sample ``max_new_tokens`` new tokens."""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def load_pretrained(
    path: str | Path,
    device: torch.device | str,
) -> Tuple[MiniGPT, Dict]:
    """Rebuild a :class:`MiniGPT` from a checkpoint written by ``train.py``.

    The checkpoint stores the architectural config alongside the weights, so the
    model is reconstructed exactly as it was trained. Returned in ``eval`` mode.

    Args:
        path: Path to a ``.pt`` checkpoint produced by ``train.save_checkpoint``.
        device: Device to place the model on.

    Returns:
        ``(model, checkpoint_dict)``.

    Raises:
        FileNotFoundError: If the checkpoint does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}\nRun `python train.py` first."
        )
    ckpt = torch.load(path, map_location=device)
    mc = ckpt["model_config"]
    model = MiniGPT(
        ckpt["vocab_size"],
        mc["n_embd"],
        mc["n_head"],
        mc["n_layer"],
        mc["block_size"],
        ckpt.get("dropout", 0.0),
        pos_type=ckpt["pos_type"],
        activation=ckpt["activation"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def get_attention_maps(
    model: MiniGPT,
    prompt: str,
    tokenizer,
    device: torch.device | str,
    layer_idx: int = 0,
) -> Tuple[torch.Tensor, List[int]]:
    """Run a forward pass and return the attention weights of one layer.

    Ported from notebook Section 13. ``tokenizer`` must expose ``encode``.

    Returns:
        ``(att_weights, ids)`` where ``att_weights`` has shape
        ``(n_head, T, T)`` for the requested layer and ``ids`` are the input
        token ids.
    """
    ids = tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    tok = model.token_emb(x)
    if model.pos_type == "learned":
        h = tok + model.pos_emb(torch.arange(x.shape[1], device=device))
    elif model.pos_type == "sinusoidal":
        h = tok + model.pos_emb_table[: x.shape[1]].unsqueeze(0)
    else:
        h = tok
    for i, block in enumerate(model.blocks):
        h_ln = block.ln1(h)
        attn_out, att_weights = block.attn(h_ln, return_attn=True)
        h = h + attn_out
        h = h + block.ff(block.ln2(h))
        if i == layer_idx:
            return att_weights[0], ids
    # Fallback (should not happen for a valid layer_idx).
    return att_weights[0], ids

"""Tokenizers for the Mini GPT-2 project (notebook Section 3).

Two tokenizers are provided:

* :class:`BPETokenizer` -- GPT-2's real byte-pair encoding via ``tiktoken``.
  This is what the main model trains on.
* :class:`CharTokenizer` -- a character-level tokenizer kept alongside purely
  so the Part C tokenizer ablation can run a fair, same-codebase comparison.

Both expose the same minimal interface (``encode`` / ``decode`` / ``n_vocab``
/ ``encode_dataset``) so downstream code is agnostic to which one is used.
"""

from __future__ import annotations

from typing import List

import tiktoken
import torch


class BPETokenizer:
    """GPT-2 byte-pair-encoding tokenizer backed by ``tiktoken``."""

    def __init__(self, encoding_name: str = "gpt2") -> None:
        self._enc = tiktoken.get_encoding(encoding_name)
        self.n_vocab: int = self._enc.n_vocab

    def encode(self, text: str) -> List[int]:
        """Encode a string into a list of token ids."""
        return self._enc.encode(text)

    def decode(self, ids: List[int]) -> str:
        """Decode a list of token ids back into a string."""
        return self._enc.decode(ids)

    def encode_dataset(self, text: str) -> torch.Tensor:
        """Encode a full corpus into a 1-D ``torch.long`` tensor."""
        return torch.tensor(self.encode(text), dtype=torch.long)


class CharTokenizer:
    """Character-level tokenizer built from a corpus (for the ablation)."""

    def __init__(self, text: str) -> None:
        chars = sorted(list(set(text)))
        self.n_vocab: int = len(chars)
        self._stoi = {ch: i for i, ch in enumerate(chars)}
        self._itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, text: str) -> List[int]:
        """Encode a string into a list of character ids."""
        return [self._stoi[c] for c in text]

    def decode(self, ids: List[int]) -> str:
        """Decode a list of character ids back into a string."""
        return "".join(self._itos[i] for i in ids)

    def encode_dataset(self, text: str) -> torch.Tensor:
        """Encode a full corpus into a 1-D ``torch.long`` tensor."""
        return torch.tensor(self.encode(text), dtype=torch.long)


def split_data(data: torch.Tensor, frac: float = 0.9) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a token tensor into train / validation halves.

    Args:
        data: 1-D tensor of token ids.
        frac: Fraction of tokens to use for training (notebook default 0.9).

    Returns:
        ``(train_data, val_data)``.
    """
    n = int(frac * len(data))
    return data[:n], data[n:]

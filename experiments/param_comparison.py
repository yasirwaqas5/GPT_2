"""Parameter-count comparison (notebook Section 6).

Instantiates (but never trains) the GPT-2 Small config purely to count its
parameters and report how much smaller the ``mini`` model is.
"""

from __future__ import annotations

from typing import Dict

import torch

from config import MODEL_PRESETS
from model import MiniGPT
from utils import count_params_breakdown, print_breakdown


def run_param_comparison(
    mini_breakdown: Dict[str, int],
    vocab_size: int,
    dropout: float,
    device: str,
) -> Dict[str, int]:
    """Print the GPT-2 Small breakdown and the mini-vs-GPT-2 size ratio.

    Args:
        mini_breakdown: Breakdown of the main model (from the training run).
        vocab_size: Vocabulary size to instantiate the comparison model with.
        dropout: Dropout used for the comparison instance.
        device: Device to place the comparison instance on.

    Returns:
        The GPT-2 Small parameter breakdown.
    """
    gpt2_cfg = MODEL_PRESETS["gpt2_small"]
    gpt2_tmp = MiniGPT(
        vocab_size,
        gpt2_cfg["n_embd"],
        gpt2_cfg["n_head"],
        gpt2_cfg["n_layer"],
        gpt2_cfg["block_size"],
        dropout,
    ).to(device)
    gpt2_breakdown = count_params_breakdown(gpt2_tmp)
    print_breakdown("GPT-2 Small (124M config, untrained \u2014 for comparison only)", gpt2_breakdown)
    del gpt2_tmp
    if device == "cuda":
        torch.cuda.empty_cache()

    print(
        f"Your model is {gpt2_breakdown['total']/mini_breakdown['total']:.1f}x "
        f"smaller than full GPT-2 Small."
    )
    return gpt2_breakdown

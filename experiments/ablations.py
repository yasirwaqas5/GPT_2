"""Part C ablations (notebook Section 15).

Each ablation trains several small variants with everything else held constant
and compares them directly. They use a reduced iteration budget
(``ABLATION_ITERS``) -- small enough to run in one sitting, large enough to
show a real, honest trend. That budget is a deliberate scientific caveat, not a
shortcut to hide.

Four ablations are included:

* 15a positional encoding: learned vs sinusoidal vs rope
* 15b activation function: relu vs gelu vs silu
* 15c tokenizer: char-level vs BPE
* 15d model scale: tiny vs mini vs large
"""

from __future__ import annotations

import time
from typing import Dict

import torch

from config import (
    ABLATION_BATCH_SIZE,
    ABLATION_CFG,
    ABLATION_DROPOUT,
    ABLATION_ITERS,
    MODEL_PRESETS,
    PLOTS_DIR,
    SCALING_BATCH_SIZE,
)
from model import MiniGPT
from tokenizer import BPETokenizer, CharTokenizer, split_data
from trainer import train_model
from utils import (
    count_params_breakdown,
    make_get_batch,
    plot_ablation_val_loss,
    plot_scaling,
)


def ablate_positional(vocab_size: int, get_batch, device: str) -> Dict[str, Dict]:
    """15a. Positional encoding: learned vs sinusoidal vs RoPE."""
    pos_results: Dict[str, Dict] = {}
    for pos_type in ["learned", "sinusoidal", "rope"]:
        m = MiniGPT(
            vocab_size, **ABLATION_CFG, dropout=ABLATION_DROPOUT, pos_type=pos_type, activation="gelu"
        ).to(device)
        r = train_model(
            m,
            get_batch,
            ABLATION_CFG["block_size"],
            ABLATION_BATCH_SIZE,
            ABLATION_ITERS,
            device,
            eval_interval=100,
            track_diagnostics=False,
            tag=f"pos={pos_type}",
        )
        pos_results[pos_type] = r
        del m
        if device == "cuda":
            torch.cuda.empty_cache()

    plot_ablation_val_loss(
        pos_results, "Positional encoding ablation", PLOTS_DIR / "ablation_positional.png"
    )
    print("Final val loss by positional encoding:")
    for pos_type, r in pos_results.items():
        print(f"  {pos_type:<12}: {r['history'][-1][2]:.4f}")
    return pos_results


def ablate_activation(vocab_size: int, get_batch, device: str) -> Dict[str, Dict]:
    """15b. Activation function: ReLU vs GELU vs SiLU."""
    act_results: Dict[str, Dict] = {}
    for act in ["relu", "gelu", "silu"]:
        m = MiniGPT(
            vocab_size, **ABLATION_CFG, dropout=ABLATION_DROPOUT, pos_type="learned", activation=act
        ).to(device)
        r = train_model(
            m,
            get_batch,
            ABLATION_CFG["block_size"],
            ABLATION_BATCH_SIZE,
            ABLATION_ITERS,
            device,
            eval_interval=100,
            track_diagnostics=False,
            tag=f"act={act}",
        )
        act_results[act] = r
        del m
        if device == "cuda":
            torch.cuda.empty_cache()

    plot_ablation_val_loss(
        act_results, "Activation function ablation", PLOTS_DIR / "ablation_activation.png"
    )
    print("Final val loss by activation:")
    for act, r in act_results.items():
        print(f"  {act:<8}: {r['history'][-1][2]:.4f}")
    return act_results


def ablate_tokenizer(text: str, device: str) -> Dict[str, Dict]:
    """15c. Tokenizer: character-level vs BPE (same dataset, same steps)."""
    bpe = BPETokenizer()
    char = CharTokenizer(text)
    bpe_data = bpe.encode_dataset(text)
    char_data = char.encode_dataset(text)

    char_train, char_val = split_data(char_data)
    char_get_batch = make_get_batch(char_train, char_val, device)
    bpe_train_small, bpe_val_small = split_data(bpe_data)
    bpe_get_batch_small = make_get_batch(bpe_train_small, bpe_val_small, device)

    tok_results: Dict[str, Dict] = {}

    t0 = time.time()
    m_char = MiniGPT(char.n_vocab, **ABLATION_CFG, dropout=ABLATION_DROPOUT).to(device)
    tok_results["char"] = train_model(
        m_char,
        char_get_batch,
        ABLATION_CFG["block_size"],
        ABLATION_BATCH_SIZE,
        ABLATION_ITERS,
        device,
        eval_interval=100,
        track_diagnostics=False,
        tag="tok=char",
    )
    char_time = time.time() - t0
    del m_char
    if device == "cuda":
        torch.cuda.empty_cache()

    t0 = time.time()
    m_bpe = MiniGPT(bpe.n_vocab, **ABLATION_CFG, dropout=ABLATION_DROPOUT).to(device)
    tok_results["bpe"] = train_model(
        m_bpe,
        bpe_get_batch_small,
        ABLATION_CFG["block_size"],
        ABLATION_BATCH_SIZE,
        ABLATION_ITERS,
        device,
        eval_interval=100,
        track_diagnostics=False,
        tag="tok=bpe",
    )
    bpe_time = time.time() - t0
    del m_bpe
    if device == "cuda":
        torch.cuda.empty_cache()

    print(f"{'Metric':<20}{'Char-level':<15}{'BPE':<15}")
    print(f"{'Vocab size':<20}{char.n_vocab:<15}{bpe.n_vocab:<15}")
    print(f"{'Tokens in dataset':<20}{len(char_data):<15,}{len(bpe_data):<15,}")
    print(
        f"{'Final val loss':<20}"
        f"{tok_results['char']['history'][-1][2]:<15.4f}"
        f"{tok_results['bpe']['history'][-1][2]:<15.4f}"
    )
    print(f"{'Wall time (s)':<20}{char_time:<15.1f}{bpe_time:<15.1f}")
    print()
    print("NOTE: char-level and BPE losses are NOT directly comparable \u2014 they're cross-entropy over")
    print("different vocabularies/units (per-character vs per-subword). Compare via generated text")
    print("quality and wall-clock efficiency, not raw loss magnitude, in your writeup.")
    return tok_results


def ablate_scaling(vocab_size: int, get_batch, device: str) -> Dict[str, Dict]:
    """15d. Model scale: tiny vs mini vs large (scaling-law style)."""
    scale_results: Dict[str, Dict] = {}
    for preset_name in ["tiny", "mini", "large"]:
        c = MODEL_PRESETS[preset_name]
        m = MiniGPT(
            vocab_size, c["n_embd"], c["n_head"], c["n_layer"], c["block_size"], dropout=ABLATION_DROPOUT
        ).to(device)
        params = count_params_breakdown(m)["total"]
        t0 = time.time()
        r = train_model(
            m,
            get_batch,
            c["block_size"],
            SCALING_BATCH_SIZE,
            ABLATION_ITERS,
            device,
            eval_interval=100,
            track_diagnostics=False,
            tag=f"scale={preset_name}",
        )
        wall_time = time.time() - t0
        peak_mem = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0
        scale_results[preset_name] = dict(
            result=r, params=params, wall_time=wall_time, peak_mem=peak_mem
        )
        del m
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    plot_scaling(scale_results, ABLATION_ITERS, PLOTS_DIR / "ablation_scaling.png")

    print(f"{'Preset':<10}{'Params (M)':<14}{'Final val loss':<18}{'Time (s)':<12}{'Peak mem (MB)':<15}")
    for n in scale_results:
        s = scale_results[n]
        print(
            f"{n:<10}{s['params']/1e6:<14.2f}"
            f"{s['result']['history'][-1][2]:<18.4f}"
            f"{s['wall_time']:<12.1f}{s['peak_mem']:<15.0f}"
        )
    return scale_results


def run_all_ablations(text: str, device: str) -> Dict[str, Dict]:
    """Run all four Part C ablations end-to-end and save their plots.

    Args:
        text: The training corpus (used to build both tokenizers).
        device: ``"cuda"`` or ``"cpu"``.

    Returns:
        A dict mapping each ablation name to its results.
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    bpe = BPETokenizer()
    bpe_data = bpe.encode_dataset(text)
    train_data, val_data = split_data(bpe_data)
    get_batch = make_get_batch(train_data, val_data, device)
    vocab_size = bpe.n_vocab

    print(
        f"Ablation config: {ABLATION_CFG}, {ABLATION_ITERS} iters each, "
        f"batch {ABLATION_BATCH_SIZE}"
    )

    print("\n=== 15a. Positional encoding ===")
    pos_results = ablate_positional(vocab_size, get_batch, device)

    print("\n=== 15b. Activation function ===")
    act_results = ablate_activation(vocab_size, get_batch, device)

    print("\n=== 15c. Tokenizer ===")
    tok_results = ablate_tokenizer(text, device)

    print("\n=== 15d. Model scale ===")
    scale_results = ablate_scaling(vocab_size, get_batch, device)

    return dict(
        positional=pos_results,
        activation=act_results,
        tokenizer=tok_results,
        scaling=scale_results,
    )

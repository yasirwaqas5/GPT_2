"""Text-generation entry point + public inference API (notebook Section 14).

Command-line usage::

    python generate.py                              # default prompts (top-k)
    python generate.py --prompt "O Romeo,"          # custom prompt
    python generate.py --strategy greedy            # pick a decoding strategy
    python generate.py --strategy top_p --top-p 0.9
    python generate.py --compare                    # all strategies, side by side
    python generate.py --experiment my_run --checkpoint best.pt

This module is the single inference surface reused by the Streamlit app -- the
app imports :func:`generate_text` / :func:`compare_strategies` from here rather
than re-implementing decoding. The decoding primitives live in :mod:`sampling`;
the model's own ``generate`` method is left untouched for notebook parity.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import torch

from config import DEFAULT_CONFIG, DEFAULT_OUTPUT_DIR, SEED, load_config
from logging_utils import get_logger, setup_logging
from model import MiniGPT, load_pretrained
from sampling import (
    GREEDY,
    STRATEGIES,
    STRATEGY_LABELS,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    generate_sequence,
    is_deterministic,
)
from tokenizer import BPETokenizer
from tracking import ExperimentDir, write_json
from utils import configure_console, get_device, set_seed

DEFAULT_PROMPTS = ["To be, or not to", "O Romeo, Romeo,", "\n"]

# The strategy line-up used by the side-by-side comparison (Part 2).
COMPARISON_SPECS = [
    ("Greedy", dict(strategy=GREEDY)),
    ("Top-K (k=50)", dict(strategy=TOP_K, top_k=50, temperature=0.8)),
    ("Top-P (p=0.9)", dict(strategy=TOP_P, top_p=0.9, temperature=0.8)),
    ("Temperature 0.2", dict(strategy=TEMPERATURE, temperature=0.2)),
    ("Temperature 1.5", dict(strategy=TEMPERATURE, temperature=1.5)),
]

# Educational notes rendered under the comparison table.
STRATEGY_EXPLANATION = {
    "Determinism": (
        "Greedy always picks the highest-probability token, so it produces the "
        "same text every run. Sampling strategies are stochastic and only "
        "reproducible when the RNG seed is fixed."
    ),
    "Diversity": (
        "Top-K and Top-P restrict sampling to a plausible subset, balancing "
        "variety against coherence. Greedy has zero diversity; high-temperature "
        "sampling has the most."
    ),
    "Repetition": (
        "Greedy and low temperatures often fall into repetitive loops. Top-K / "
        "Top-P and higher temperatures break out of loops by keeping alternative "
        "tokens in play."
    ),
    "Creativity": (
        "Nucleus (Top-P) sampling tends to read as the most 'creative-yet-"
        "coherent' because the candidate set adapts to the model's confidence. "
        "Temperature 1.5 is more surprising but less coherent."
    ),
    "Randomness": (
        "Temperature scales how flat the distribution is before sampling: 0.2 is "
        "nearly greedy, 1.0 is the model's raw distribution, and 1.5 injects "
        "substantial randomness."
    ),
}


# --------------------------------------------------------------------------- #
# Inference API (imported by app.py -- do not duplicate this elsewhere)
# --------------------------------------------------------------------------- #
def generate_text(
    model: MiniGPT,
    tokenizer: BPETokenizer,
    prompt: str,
    device: str,
    strategy: str = TOP_K,
    temperature: float = 0.8,
    top_k: Optional[int] = 50,
    top_p: Optional[float] = 0.9,
    max_new_tokens: int = 150,
    seed: Optional[int] = None,
) -> str:
    """Generate a completion for ``prompt`` using the chosen decoding strategy.

    Args:
        seed: If given, reseed the RNG first so sampling is reproducible. Greedy
            is deterministic regardless.
    """
    if seed is not None:
        set_seed(seed)
    ids = tokenizer.encode(prompt) if prompt.strip() else tokenizer.encode("\n")
    ctx = torch.tensor([ids], dtype=torch.long, device=device)
    out = generate_sequence(
        model,
        ctx,
        max_new_tokens=max_new_tokens,
        strategy=strategy,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )[0].tolist()
    return tokenizer.decode(out)


def generate(
    model: MiniGPT,
    tokenizer: BPETokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> str:
    """Backward-compatible top-k generation (preserves the Phase 1/2 signature)."""
    return generate_text(
        model,
        tokenizer,
        prompt,
        device,
        strategy=TOP_K,
        temperature=temperature,
        top_k=top_k,
        max_new_tokens=max_new_tokens,
    )


def compare_strategies(
    model: MiniGPT,
    tokenizer: BPETokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 150,
    seed: int = SEED,
) -> List[Dict]:
    """Generate the same prompt with every comparison strategy (Part 2).

    Returns a list of ``{"label", "params", "deterministic", "text"}`` dicts.
    Each strategy is seeded identically so the comparison is reproducible.
    """
    results: List[Dict] = []
    for label, params in COMPARISON_SPECS:
        text = generate_text(
            model, tokenizer, prompt, device, max_new_tokens=max_new_tokens, seed=seed, **params
        )
        results.append(
            {
                "label": label,
                "params": params,
                "deterministic": is_deterministic(params["strategy"]),
                "text": text,
            }
        )
    return results


def _preview(text: str, limit: int = 160) -> str:
    """One-line preview of generated text for a markdown table cell."""
    flat = " ".join(text.split())
    return flat[:limit] + ("…" if len(flat) > limit else "")


def format_comparison_markdown(prompt: str, checkpoint: str, results: List[Dict]) -> str:
    """Render the comparison as a Markdown document (table + full text + notes)."""
    lines = [
        "# Generation Strategy Comparison",
        "",
        f"**Prompt:** `{prompt}`",
        "",
        f"**Checkpoint:** `{checkpoint}`",
        "",
        "| Strategy | Determinism | Output preview |",
        "| --- | --- | --- |",
    ]
    for r in results:
        det = "deterministic" if r["deterministic"] else "stochastic"
        lines.append(f"| {r['label']} | {det} | {_preview(r['text'])} |")
    lines.append("")
    lines.append("## Full outputs")
    for r in results:
        lines += ["", f"### {r['label']}", "", "```", r["text"], "```"]
    lines.append("")
    lines.append("## How the strategies differ")
    for key, text in STRATEGY_EXPLANATION.items():
        lines.append(f"- **{key}:** {text}")
    return "\n".join(lines) + "\n"


def save_comparison(expdir: ExperimentDir, prompt: str, checkpoint: str, results: List[Dict]) -> None:
    """Persist the comparison (Markdown + JSON) inside the experiment folder."""
    expdir.dir.mkdir(parents=True, exist_ok=True)
    with open(expdir.comparison_md, "w", encoding="utf-8") as f:
        f.write(format_comparison_markdown(prompt, checkpoint, results))
    write_json(
        {"prompt": prompt, "checkpoint": checkpoint, "results": results, "notes": STRATEGY_EXPLANATION},
        expdir.comparison_json,
    )


def resolve_checkpoint(args: argparse.Namespace, expdir: ExperimentDir) -> Path:
    """Resolve the checkpoint to load (explicit ``--checkpoint`` or discovery)."""
    if args.checkpoint:
        path = expdir.resolve_checkpoint(args.checkpoint)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path
    path = expdir.discover_checkpoint(prefer="best")
    if path is None:
        raise FileNotFoundError(
            f"No checkpoint found in {expdir.checkpoints}\nRun `python train.py` first."
        )
    return path


def main() -> None:
    """CLI entry point: load a checkpoint and generate (or compare strategies)."""
    configure_console()
    parser = argparse.ArgumentParser(description="Generate text with a trained Mini GPT-2.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--experiment", type=str, default=None, help="Experiment folder name (default: config name).")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Output root (default: experiments/).")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint to load (bare name resolves within the run).")
    parser.add_argument("--prompt", type=str, default=None, help="Prompt to complete.")
    parser.add_argument("--strategy", type=str, default=TOP_K, choices=STRATEGIES, help="Decoding strategy.")
    parser.add_argument("--max-new-tokens", type=int, default=150)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--compare", action="store_true", help="Run every strategy on the prompt and save a comparison.")
    args = parser.parse_args()

    setup_logging(log_file=None)
    log = get_logger()
    set_seed(SEED)
    device = get_device()
    cfg = load_config(args.config)
    expdir = ExperimentDir(root=args.output, name=args.experiment or cfg.name)

    ckpt_path = resolve_checkpoint(args, expdir)
    log.info(f"loading checkpoint {ckpt_path}")
    model, _ = load_pretrained(ckpt_path, device)
    tokenizer = BPETokenizer()

    if args.compare:
        prompt = args.prompt if args.prompt is not None else "The future of AI is"
        log.info(f"comparing strategies on prompt {prompt!r}")
        results = compare_strategies(model, tokenizer, prompt, device, max_new_tokens=args.max_new_tokens)
        save_comparison(expdir, prompt, str(ckpt_path), results)
        print(format_comparison_markdown(prompt, str(ckpt_path), results))
        log.info(f"saved comparison -> {expdir.comparison_md}")
        return

    prompts = [args.prompt] if args.prompt is not None else DEFAULT_PROMPTS
    log.info(f"strategy: {STRATEGY_LABELS[args.strategy]}")
    for prompt in prompts:
        text = generate_text(
            model,
            tokenizer,
            prompt,
            device,
            strategy=args.strategy,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            max_new_tokens=args.max_new_tokens,
        )
        print(f">>> {prompt!r}\n{text}\n{'-'*60}")


if __name__ == "__main__":
    main()

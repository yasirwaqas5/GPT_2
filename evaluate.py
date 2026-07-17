"""Evaluation entry point for the Mini GPT-2 project.

Reports the Level-1 metrics (throughput, memory, perplexity) from Section 9 and
regenerates the diagnostic plots (Sections 10-13) from a completed training run.

    python evaluate.py                            # evaluate the 'mini' run
    python evaluate.py --config configs/tiny.yaml
    python evaluate.py --experiment my_experiment

Requires that ``python train.py`` has already produced an experiment folder
(``experiments/<name>/``) with a checkpoint and ``metrics.json``.
"""

from __future__ import annotations

import argparse
import math

from config import DEFAULT_CONFIG, DEFAULT_OUTPUT_DIR, SEED, load_config
from logging_utils import get_logger, setup_logging
from model import get_attention_maps, load_pretrained
from tokenizer import BPETokenizer
from tracking import ExperimentDir
from utils import (
    configure_console,
    get_device,
    load_report,
    plot_activations,
    plot_attention_maps,
    plot_grad_norms,
    plot_loss_lr,
    set_seed,
)


def report_metrics(history: list, gpu_stats: dict) -> None:
    """Log throughput, memory and perplexity (notebook Section 9)."""
    log = get_logger()
    avg_ms_per_it = history[-1][4] * 1000
    avg_tok_per_sec = history[-1][5]
    final_val_loss = history[-1][2]
    perplexity = math.exp(final_val_loss)

    log.info(f"avg. speed:       {avg_ms_per_it:.1f} ms/iteration  |  {avg_tok_per_sec:,.0f} tokens/sec")
    log.info(f"final train loss: {history[-1][1]:.4f}")
    log.info(f"final val loss:   {final_val_loss:.4f}")
    log.info(f"perplexity:       {perplexity:.2f}")
    if gpu_stats:
        g = gpu_stats
        log.info(
            f"GPU memory — allocated: {g['allocated_mb']:.0f} MB | "
            f"reserved: {g['reserved_mb']:.0f} MB | peak: {g['peak_mb']:.0f} MB"
        )
    else:
        log.info("GPU memory: N/A (running on CPU)")


def main() -> None:
    """CLI entry point: report metrics and regenerate diagnostic plots for a run."""
    configure_console()
    parser = argparse.ArgumentParser(description="Evaluate a trained Mini GPT-2 run.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG))
    parser.add_argument("--experiment", type=str, default=None, help="Experiment folder name (default: config name).")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Output root (default: experiments/).")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint to load (bare name resolves within the run).")
    args = parser.parse_args()

    setup_logging(log_file=None)
    log = get_logger()
    set_seed(SEED)
    device = get_device()
    cfg = load_config(args.config)
    expdir = ExperimentDir(root=args.output, name=args.experiment or cfg.name)
    name = expdir.name

    if not expdir.metrics_json.exists():
        raise FileNotFoundError(
            f"No metrics.json in {expdir.dir}\nRun `python train.py` first."
        )
    report = load_report(expdir.metrics_json)
    history = report["history"]

    report_metrics(history, report.get("gpu_stats", {}))

    expdir.plots.mkdir(parents=True, exist_ok=True)
    plot_loss_lr(history, name, expdir.loss_curve_png)
    if report.get("grad_norms"):
        plot_grad_norms(report["grad_norms"], name, expdir.gradient_norms_png)
    if report.get("activations"):
        plot_activations(report["activations"], name, expdir.activation_statistics_png)

    ckpt_path = (
        expdir.resolve_checkpoint(args.checkpoint)
        if args.checkpoint
        else expdir.discover_checkpoint(prefer="best")
    )
    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint found in {expdir.checkpoints}\nRun `python train.py` first."
        )
    model, _ = load_pretrained(ckpt_path, device)
    tokenizer = BPETokenizer()
    att_weights, ids = get_attention_maps(model, "To be, or not to", tokenizer, device, layer_idx=0)
    tokens = [tokenizer.decode([t]) for t in ids]
    plot_attention_maps(att_weights, tokens, expdir.attention_heatmap_png, layer_idx=0)
    log.info(f"diagnostic plots written to {expdir.plots}")


if __name__ == "__main__":
    main()

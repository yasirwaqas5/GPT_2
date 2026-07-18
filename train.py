"""Training entry point for the Mini GPT-2 project.

Primary command. By default it runs the *main* training loop only (the notebook
remains the full engineering report) and writes every artifact into a
self-contained experiment folder ``experiments/<name>/``:

    python train.py                            # main training (config: mini)
    python train.py --config configs/tiny.yaml
    python train.py --resume                   # resume from the run's latest.pt
    python train.py --experiment my_experiment # custom experiment folder name
    python train.py --checkpoint latest.pt     # resume from a named checkpoint
    python train.py --output experiments/      # choose the output root
    python train.py --ablation                 # run the Part C ablation studies

A default run performs:
    1. load configuration from YAML (and snapshot it)
    2. load the local dataset
    3. build the BPE tokenizer
    4. build the model + parameter report
    5. train the model (saving latest.pt / best.pt)
    6. run a final validation estimate
    7. save metrics.json + training_summary.json
    8. save diagnostic plots
    9. save generated samples

The training numerics are unchanged from Phase 1 / the notebook: Phase 2 only
adds experiment tracking, checkpointing, logging, reproducibility and reporting.
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Dict, Optional, Tuple

import torch

from config import (
    DEFAULT_CONFIG,
    DEFAULT_DATASET,
    DEFAULT_OUTPUT_DIR,
    SEED,
    ExperimentConfig,
    load_config,
)
from experiments import run_all_ablations, run_param_comparison
from logging_utils import get_logger, setup_logging
from model import MiniGPT, get_attention_maps
from tokenizer import BPETokenizer, split_data
from tracking import (
    CheckpointManager,
    ExperimentDir,
    collect_repro_info,
    ensure_base_dirs,
    write_json,
)
from trainer import estimate_loss, train_model
from utils import (
    configure_console,
    count_params_breakdown,
    get_device,
    load_dataset,
    make_get_batch,
    plot_activations,
    plot_attention_maps,
    plot_grad_norms,
    plot_loss_lr,
    print_breakdown,
    set_seed,
)

# Sample prompts used for generation after training (notebook Section 14).
SAMPLE_PROMPTS = ["To be, or not to", "O Romeo, Romeo,", "\n"]


def build_model(cfg: ExperimentConfig, vocab_size: int, device: str) -> MiniGPT:
    """Instantiate a :class:`MiniGPT` from an experiment config."""
    m = cfg.model
    return MiniGPT(
        vocab_size,
        m.n_embd,
        m.n_head,
        m.n_layer,
        m.block_size,
        cfg.training.dropout,
        pos_type=cfg.pos_type,
        activation=cfg.activation,
    ).to(device)


def resolve_resume(
    args: argparse.Namespace,
    expdir: ExperimentDir,
    model: MiniGPT,
    device: str,
) -> Tuple[int, Optional[dict]]:
    """Load weights/optimizer for ``--resume`` / ``--checkpoint`` (auto-discovery).

    Returns ``(start_iter, optimizer_state)``; ``(0, None)`` for a fresh run.
    """
    log = get_logger()
    ckpt_path = None
    if args.checkpoint:
        ckpt_path = expdir.resolve_checkpoint(args.checkpoint)
    elif args.resume:
        ckpt_path = expdir.discover_checkpoint(prefer="latest")
        if ckpt_path is None:
            raise FileNotFoundError(
                f"Cannot resume: no checkpoint found in {expdir.checkpoints}"
            )
    if ckpt_path is None:
        return 0, None
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    start_iter = ckpt.get("iter", 0) + 1
    log.info(f"resuming from {ckpt_path} at iteration {start_iter}")
    return start_iter, ckpt.get("optimizer")


def save_samples(expdir: ExperimentDir, model: MiniGPT, tokenizer: BPETokenizer, device: str) -> None:
    """Generate and save text samples for a few fixed prompts (Section 14)."""
    log = get_logger()
    model.eval()
    lines = []
    for prompt in SAMPLE_PROMPTS:
        ctx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(ctx, max_new_tokens=150, temperature=0.8, top_k=50)[0].tolist()
        block = f">>> {prompt!r}\n{tokenizer.decode(out)}\n{'-'*60}"
        log.info(f"sample {prompt!r} generated ({len(out)} tokens)")
        lines.append(block)
    model.train()
    with open(expdir.generated_samples_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log.info(f"saved samples -> {expdir.generated_samples_txt}")


def save_plots(expdir: ExperimentDir, result: Dict, model: MiniGPT, tokenizer: BPETokenizer, device: str) -> None:
    """Write the diagnostic plots (notebook Sections 10-13) into the run folder."""
    log = get_logger()
    name = expdir.name

    plot_loss_lr(result["history"], name, expdir.loss_curve_png)
    if result["grad_norms"]:
        plot_grad_norms(result["grad_norms"], name, expdir.gradient_norms_png)
    if result["activations"]:
        plot_activations(result["activations"], name, expdir.activation_statistics_png)

    # Attention heatmaps for layer 0 on a sample prompt.
    model.eval()
    att_weights, ids = get_attention_maps(model, "To be, or not to", tokenizer, device, layer_idx=0)
    tokens = [tokenizer.decode([t]) for t in ids]
    plot_attention_maps(att_weights, tokens, expdir.attention_heatmap_png, layer_idx=0)
    model.train()
    log.info(f"saved diagnostic plots -> {expdir.plots}")


def save_reports(
    expdir: ExperimentDir,
    cfg: ExperimentConfig,
    result: Dict,
    final: Dict[str, float],
    ckpt_mgr: CheckpointManager,
    param_report: Dict,
    repro: Dict,
    wall_time: float,
) -> None:
    """Write metrics.json, training_summary.json and parameter_report.json."""
    log = get_logger()

    # Per-step metrics (everything except the live optimizer object).
    write_json(
        dict(
            tag=result["tag"],
            final_iter=result["final_iter"],
            history=result["history"],
            grad_norms=result["grad_norms"],
            activations=result["activations"],
            gpu_stats=result["gpu_stats"],
        ),
        expdir.metrics_json,
    )

    write_json(param_report, expdir.parameter_report_json)

    hist = result["history"]
    throughput = (
        {"ms_per_iter": hist[-1][4] * 1000, "tokens_per_sec": hist[-1][5]}
        if hist
        else {}
    )
    summary = dict(
        experiment=expdir.name,
        config=cfg.to_dict(),
        iterations=dict(final_iter=result["final_iter"], max_iters=cfg.training.max_iters),
        final=dict(
            train_loss=final["train"],
            val_loss=final["val"],
            perplexity=math.exp(final["val"]),
        ),
        best=dict(val_loss=ckpt_mgr.best_val, iter=ckpt_mgr.best_iter),
        throughput=throughput,
        gpu_stats=result["gpu_stats"],
        wall_time_sec=wall_time,
        reproducibility=repro,
        checkpoints=dict(
            latest=str(expdir.latest_ckpt),
            best=str(expdir.best_ckpt),
        ),
    )
    write_json(summary, expdir.training_summary_json)
    log.info(f"saved metrics + summary -> {expdir.dir}")


def log_experiment_summary(expdir: ExperimentDir, final: Dict[str, float], ckpt_mgr: CheckpointManager, wall_time: float) -> None:
    """Log a concise end-of-run summary (task 3)."""
    log = get_logger()
    log.info("=" * 60)
    log.info(f"experiment '{expdir.name}' complete")
    log.info(f"  final train loss : {final['train']:.4f}")
    log.info(f"  final val loss   : {final['val']:.4f}  (perplexity {math.exp(final['val']):.2f})")
    log.info(f"  best val loss    : {ckpt_mgr.best_val:.4f} @ step {ckpt_mgr.best_iter}")
    log.info(f"  wall time        : {wall_time:.1f} s")
    log.info(f"  artifacts        : {expdir.dir}")
    log.info("=" * 60)


def run_training(args: argparse.Namespace) -> None:
    """Execute the main training pipeline (default command)."""
    ensure_base_dirs()
    cfg = load_config(args.config)
    exp_name = args.experiment or cfg.name
    expdir = ExperimentDir(root=args.output, name=exp_name).create()

    log = setup_logging(log_file=expdir.log_file)
    set_seed(SEED)
    device = get_device()
    repro = collect_repro_info(device, seed=SEED)
    log.info(f"experiment '{exp_name}' -> {expdir.dir}")
    log.info(f"config: {cfg.name} -> {cfg.model.as_dict()}")
    log.info(f"git commit: {repro['git_commit']} | device: {device} | python {repro['python']}")

    expdir.save_config_snapshot(cfg)

    text = load_dataset(args.data)
    tokenizer = BPETokenizer()
    data = tokenizer.encode_dataset(text)
    log.info(f"BPE vocab size: {tokenizer.n_vocab} | token count: {data.shape[0]}")

    train_data, val_data = split_data(data)
    get_batch = make_get_batch(train_data, val_data, device)

    model = build_model(cfg, tokenizer.n_vocab, device)
    mini_breakdown = count_params_breakdown(model)
    print_breakdown(f"Mini GPT ({cfg.name})", mini_breakdown)
    # Notebook Section 6: instantiate (never train) the GPT-2 Small config purely
    # to count its parameters and report how much smaller this model is.
    gpt2_breakdown = run_param_comparison(mini_breakdown, tokenizer.n_vocab, cfg.training.dropout, device)
    param_report = dict(
        config_name=cfg.name,
        model=cfg.model.as_dict(),
        mini=mini_breakdown,
        gpt2_small=gpt2_breakdown,
        ratio_to_gpt2_small=gpt2_breakdown["total"] / mini_breakdown["total"],
    )

    start_iter, optimizer_state = resolve_resume(args, expdir, model, device)

    t = cfg.training
    save_interval = args.save_interval if args.save_interval is not None else t.eval_interval
    ckpt_mgr = CheckpointManager(expdir, cfg, tokenizer.n_vocab, save_interval)
    if args.resume or args.checkpoint:
        # Preserve an already-better best.pt across a resume.
        ckpt_mgr.seed_best_from_disk()

    t0 = time.time()
    result = train_model(
        model,
        get_batch,
        cfg.model.block_size,
        t.batch_size,
        t.max_iters,
        device,
        max_lr=t.max_lr,
        warmup_iters=t.warmup_iters,
        eval_interval=t.eval_interval,
        eval_iters=t.eval_iters,
        weight_decay=t.weight_decay,
        grad_clip=t.grad_clip,
        track_diagnostics=True,
        tag=exp_name,
        start_iter=start_iter,
        optimizer_state=optimizer_state,
        on_eval=ckpt_mgr.on_eval,
    )
    wall_time = time.time() - t0
    log.info("training complete")

    def _safe(step: str, fn) -> None:
        """Run a post-training step; log and continue if it fails.

        Reliability: the incremental checkpoints are already on disk, so one
        failing report/plot must never abort the remaining artifacts.
        """
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 — isolate post-training steps
            log.error(f"post-training step '{step}' failed: {exc}")

    # Final validation estimate (fall back to the last recorded losses on error).
    try:
        final = estimate_loss(model, get_batch, cfg.model.block_size, t.batch_size, t.eval_iters)
    except Exception as exc:  # noqa: BLE001
        log.error(f"final estimate_loss failed: {exc}; using last recorded losses")
        last = result["history"][-1] if result["history"] else None
        final = {"train": last[1], "val": last[2]} if last else {"train": float("nan"), "val": float("nan")}
    log.info(f"final — train loss: {final['train']:.4f} | val loss: {final['val']:.4f}")

    # Checkpoint finalize first (most important), then reports — each isolated.
    _safe("checkpoint finalize",
          lambda: ckpt_mgr.finalize(model, result["optimizer"], result["final_iter"], final["val"]))
    _safe("plots", lambda: save_plots(expdir, result, model, tokenizer, device))
    _safe("reports", lambda: save_reports(expdir, cfg, result, final, ckpt_mgr, param_report, repro, wall_time))
    _safe("samples", lambda: save_samples(expdir, model, tokenizer, device))
    _safe("summary", lambda: log_experiment_summary(expdir, final, ckpt_mgr, wall_time))


def run_ablations(args: argparse.Namespace) -> None:
    """Execute the Part C ablation studies (``--ablation``)."""
    ensure_base_dirs()
    setup_logging(log_file=None)
    set_seed(SEED)
    device = get_device()
    text = load_dataset(args.data)
    run_all_ablations(text, device)
    get_logger().info("ablations complete")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train the Mini GPT-2 model.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG),
        help="Path to a YAML config (default: configs/mini.yaml).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=str(DEFAULT_DATASET),
        help="Path to the dataset text file (default: datasets/tinyshakespeare.txt).",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        help="Experiment folder name (default: the config name).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output root for experiment folders (default: experiments/).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from this experiment's latest checkpoint.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Resume from a specific checkpoint (bare name resolves within the run's checkpoints/).",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=None,
        help="Iterations between latest.pt saves (default: the config's eval_interval).",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run the Part C ablation studies instead of the main training run.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point: dispatch to ablations or the main training run."""
    configure_console()
    args = parse_args()
    if args.ablation:
        run_ablations(args)
    else:
        run_training(args)


if __name__ == "__main__":
    main()

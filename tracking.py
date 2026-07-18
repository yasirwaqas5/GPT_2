"""Experiment tracking, checkpoint management and reproducibility (Phase 2).

This is pure engineering scaffolding around the unchanged training code:

* :class:`ExperimentDir` -- a self-contained output folder per run
  (``experiments/<name>/``) holding config, metrics, samples, plots, logs and
  checkpoints.
* :class:`CheckpointManager` -- writes ``latest.pt`` on a configurable interval
  and ``best.pt`` whenever validation loss improves, and discovers checkpoints
  for resuming / evaluation / generation.
* :func:`collect_repro_info` -- git commit, environment, device and seed, so a
  run can be reproduced later.

None of this touches the model, optimizer, or training loop numerics.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import torch
import yaml

from config import (
    BASE_DIRS,
    PROJECT_ROOT,
    SEED,
    ExperimentConfig,
)
from logging_utils import get_logger

LATEST_NAME = "latest.pt"
BEST_NAME = "best.pt"


# --------------------------------------------------------------------------- #
# Directory management (task 7)
# --------------------------------------------------------------------------- #
def ensure_base_dirs() -> None:
    """Create the top-level project directories if missing (idempotent)."""
    for d in BASE_DIRS:
        d.mkdir(parents=True, exist_ok=True)


def write_json(obj: Dict, path: str | Path) -> None:
    """Write ``obj`` as pretty JSON, creating parent dirs as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def atomic_torch_save(payload: Dict, path: str | Path) -> None:
    """Save ``payload`` to ``path`` atomically.

    Writes to a temporary file in the same directory and then renames it over
    ``path`` (``os.replace`` is atomic on a single volume). This guarantees the
    checkpoint on disk is always a complete file: an interruption (Ctrl+C, power
    loss, OOM) mid-write leaves the previous good checkpoint intact rather than a
    truncated, unloadable one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Per-run output folder (tasks 2 & 6)
# --------------------------------------------------------------------------- #
@dataclass
class ExperimentDir:
    """Filesystem layout for a single experiment run.

    Layout::

        <root>/<name>/
            config.yaml
            metrics.json
            training_summary.json
            generated_samples.txt
            parameter_report.json
            checkpoints/{latest.pt,best.pt}
            plots/{loss_curve,gradient_norms,attention_heatmap,activation_statistics}.png
            logs/train.log
    """

    root: Path
    name: str

    @property
    def dir(self) -> Path:
        return Path(self.root) / self.name

    @property
    def checkpoints(self) -> Path:
        return self.dir / "checkpoints"

    @property
    def plots(self) -> Path:
        return self.dir / "plots"

    @property
    def logs(self) -> Path:
        return self.dir / "logs"

    # --- individual files ------------------------------------------------- #
    @property
    def config_yaml(self) -> Path:
        return self.dir / "config.yaml"

    @property
    def metrics_json(self) -> Path:
        return self.dir / "metrics.json"

    @property
    def training_summary_json(self) -> Path:
        return self.dir / "training_summary.json"

    @property
    def generated_samples_txt(self) -> Path:
        return self.dir / "generated_samples.txt"

    @property
    def parameter_report_json(self) -> Path:
        return self.dir / "parameter_report.json"

    @property
    def log_file(self) -> Path:
        return self.logs / "train.log"

    @property
    def latest_ckpt(self) -> Path:
        return self.checkpoints / LATEST_NAME

    @property
    def best_ckpt(self) -> Path:
        return self.checkpoints / BEST_NAME

    @property
    def comparison_md(self) -> Path:
        return self.dir / "generation_comparison.md"

    @property
    def comparison_json(self) -> Path:
        return self.dir / "generation_comparison.json"

    @property
    def loss_curve_png(self) -> Path:
        return self.plots / "loss_curve.png"

    @property
    def gradient_norms_png(self) -> Path:
        return self.plots / "gradient_norms.png"

    @property
    def attention_heatmap_png(self) -> Path:
        return self.plots / "attention_heatmap.png"

    @property
    def activation_statistics_png(self) -> Path:
        return self.plots / "activation_statistics.png"

    def create(self) -> "ExperimentDir":
        """Create the experiment folder and its subdirectories."""
        for d in (self.dir, self.checkpoints, self.plots, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def save_config_snapshot(self, cfg: ExperimentConfig) -> None:
        """Write a YAML snapshot of the config used for this run (task 4)."""
        with open(self.config_yaml, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)

    def discover_checkpoint(self, prefer: str = "best") -> Optional[Path]:
        """Return an existing checkpoint path, or ``None`` if none exist.

        Args:
            prefer: ``"best"`` returns ``best.pt`` when present (falling back to
                ``latest.pt``); ``"latest"`` prefers ``latest.pt``.
        """
        order = (
            (self.best_ckpt, self.latest_ckpt)
            if prefer == "best"
            else (self.latest_ckpt, self.best_ckpt)
        )
        for path in order:
            if path.exists():
                return path
        return None

    def resolve_checkpoint(self, name_or_path: str) -> Path:
        """Resolve a ``--checkpoint`` argument to a concrete path.

        A bare filename (e.g. ``latest.pt``) is looked up in this run's
        ``checkpoints/`` folder; anything path-like is used as given.
        """
        p = Path(name_or_path)
        if p.parent == Path(".") and not p.exists():
            return self.checkpoints / name_or_path
        return p

    def available_checkpoints(self) -> List[Path]:
        """List existing ``.pt`` checkpoints in this run (best first, then latest)."""
        found: List[Path] = []
        for path in (self.best_ckpt, self.latest_ckpt):
            if path.exists():
                found.append(path)
        # Include any other .pt files (e.g. manual snapshots).
        if self.checkpoints.exists():
            for path in sorted(self.checkpoints.glob("*.pt")):
                if path not in found:
                    found.append(path)
        return found


# --------------------------------------------------------------------------- #
# Experiment discovery (Phase 3 -- read-only helpers for the app / CLI)
# --------------------------------------------------------------------------- #
def list_experiments(root: str | Path = None) -> List[ExperimentDir]:
    """Return experiment folders under ``root`` that hold run artifacts.

    A directory qualifies if it contains ``metrics.json`` or a ``checkpoints``
    folder. Sorted newest-first by modification time.
    """
    from config import DEFAULT_OUTPUT_DIR

    root = Path(root) if root is not None else DEFAULT_OUTPUT_DIR
    if not root.exists():
        return []
    experiments: List[ExperimentDir] = []
    for child in root.iterdir():
        if not child.is_dir() or child.name in {"__pycache__"}:
            continue
        if (child / "metrics.json").exists() or (child / "checkpoints").is_dir():
            experiments.append(ExperimentDir(root=root, name=child.name))
    experiments.sort(key=lambda e: e.dir.stat().st_mtime, reverse=True)
    return experiments


# --------------------------------------------------------------------------- #
# Checkpoint management (task 1)
# --------------------------------------------------------------------------- #
class CheckpointManager:
    """Saves ``latest.pt`` / ``best.pt`` during training and after it finishes.

    The checkpoint payload is identical in schema to Phase 1's (so
    :func:`model.load_pretrained` and ``--resume`` keep working); it merely adds
    a ``val_loss`` field for bookkeeping.
    """

    def __init__(
        self,
        expdir: ExperimentDir,
        cfg: ExperimentConfig,
        vocab_size: int,
        save_interval: int,
    ) -> None:
        self.expdir = expdir
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.save_interval = max(1, int(save_interval))
        self.best_val: float = float("inf")
        self.best_iter: Optional[int] = None
        self._log = get_logger()

    def _payload(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        it: int,
        val_loss: float,
    ) -> Dict:
        return {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iter": it,
            "val_loss": val_loss,
            "model_config": self.cfg.model.as_dict(),
            "dropout": self.cfg.training.dropout,
            "pos_type": self.cfg.pos_type,
            "activation": self.cfg.activation,
            "vocab_size": self.vocab_size,
            "config_name": self.cfg.name,
        }

    def save_latest(self, model, optimizer, it: int, val_loss: float) -> None:
        atomic_torch_save(self._payload(model, optimizer, it, val_loss), self.expdir.latest_ckpt)
        self._log.info("checkpoint: saved latest.pt @ step %d (val %.4f)", it, val_loss)

    def save_best(self, model, optimizer, it: int, val_loss: float) -> None:
        atomic_torch_save(self._payload(model, optimizer, it, val_loss), self.expdir.best_ckpt)
        self._log.info("checkpoint: new best.pt @ step %d (val %.4f)", it, val_loss)

    def seed_best_from_disk(self) -> None:
        """Restore ``best_val`` / ``best_iter`` from an existing ``best.pt``.

        Called on ``--resume`` so a resumed run does not overwrite an already-
        better ``best.pt`` with its first post-resume evaluation. A missing or
        unreadable ``best.pt`` is ignored (training continues either way).
        """
        p = self.expdir.best_ckpt
        if not p.exists():
            return
        try:
            ck = torch.load(p, map_location="cpu")
            if "val_loss" in ck:
                self.best_val = float(ck["val_loss"])
                self.best_iter = ck.get("iter", self.best_iter)
                self._log.info("resume: best.pt val %.4f @ step %s preserved",
                               self.best_val, self.best_iter)
        except Exception as exc:  # noqa: BLE001 — never let a bad best.pt block training
            self._log.warning("resume: could not read best.pt (%s); ignoring", exc)

    def on_eval(self, it: int, losses: Dict[str, float], model, optimizer) -> None:
        """Callback invoked by ``train_model`` at each evaluation step."""
        val = losses["val"]
        if it % self.save_interval == 0:
            self.save_latest(model, optimizer, it, val)
        if val < self.best_val:
            self.best_val = val
            self.best_iter = it
            self.save_best(model, optimizer, it, val)

    def finalize(self, model, optimizer, it: int, val_loss: float) -> None:
        """Always persist the final state; ensure ``best.pt`` exists."""
        self.save_latest(model, optimizer, it, val_loss)
        if self.best_iter is None or val_loss < self.best_val:
            self.best_val = min(self.best_val, val_loss)
            self.best_iter = it
            self.save_best(model, optimizer, it, val_loss)


# --------------------------------------------------------------------------- #
# Reproducibility (task 4)
# --------------------------------------------------------------------------- #
def _git_commit() -> Optional[str]:
    """Return the current git commit hash, or ``None`` if unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _package_versions() -> Dict[str, str]:
    """Best-effort versions of the key dependencies."""
    from importlib import metadata

    versions: Dict[str, str] = {}
    for pkg in ("torch", "numpy", "tiktoken", "matplotlib", "PyYAML"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


def collect_repro_info(device: str, seed: int = SEED) -> Dict:
    """Gather git / environment / device / seed info for a run snapshot."""
    info: Dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "git_commit": _git_commit() or "unavailable",
        "device": device,
        "cuda_available": torch.cuda.is_available(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _package_versions(),
    }
    if device == "cuda" and torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
    return info

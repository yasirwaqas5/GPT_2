"""Configuration for the Mini GPT-2 project.

This module centralizes every hyperparameter that the notebook defined inline
(Sections 4 and 15) so that the rest of the codebase can stay free of magic
numbers. Configurations are loaded from the YAML files in ``configs/`` and
validated into typed dataclasses.

The values here are a 1:1 port of the notebook -- nothing has been re-tuned.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml

# --------------------------------------------------------------------------- #
# Project paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT: Path = Path(__file__).resolve().parent
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"
DATASETS_DIR: Path = PROJECT_ROOT / "datasets"
CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"
PLOTS_DIR: Path = PROJECT_ROOT / "plots"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"

# Per-run outputs live under EXPERIMENTS_DIR / <experiment-name> / ... by default.
DEFAULT_OUTPUT_DIR: Path = EXPERIMENTS_DIR

# Top-level directories ensured on startup (Phase 2, task 7).
BASE_DIRS: tuple[Path, ...] = (
    CHECKPOINTS_DIR,
    PLOTS_DIR,
    REPORTS_DIR,
    EXPERIMENTS_DIR,
    LOGS_DIR,
)

DEFAULT_DATASET: Path = DATASETS_DIR / "tinyshakespeare.txt"
DEFAULT_CONFIG: Path = CONFIGS_DIR / "mini.yaml"

# Global random seed (notebook: ``torch.manual_seed(1337)``).
SEED: int = 1337

# --------------------------------------------------------------------------- #
# Raw model presets (notebook Section 4)
#
# ``mini`` is the main model this project is built around. ``tiny`` / ``large``
# are used by the scaling ablation, and ``gpt2_small`` exists purely for the
# parameter-count comparison in Section 6 (it is never trained).
# --------------------------------------------------------------------------- #
MODEL_PRESETS: Dict[str, Dict[str, int]] = {
    "tiny": dict(n_embd=128, n_head=4, n_layer=4, block_size=128),
    "mini": dict(n_embd=384, n_head=6, n_layer=6, block_size=256),
    "large": dict(n_embd=512, n_head=8, n_layer=8, block_size=256),
    "gpt2_small": dict(n_embd=768, n_head=12, n_layer=12, block_size=1024),
}

# --------------------------------------------------------------------------- #
# Ablation defaults (notebook Section 15)
# --------------------------------------------------------------------------- #
ABLATION_ITERS: int = 800
ABLATION_CFG: Dict[str, int] = dict(n_embd=192, n_head=4, n_layer=4, block_size=128)
ABLATION_BATCH_SIZE: int = 48
ABLATION_DROPOUT: float = 0.1
# The scaling ablation uses a fixed batch size of 32 across presets.
SCALING_BATCH_SIZE: int = 32


@dataclass
class ModelConfig:
    """Architectural dimensions of a :class:`model.MiniGPT` instance."""

    n_embd: int
    n_head: int
    n_layer: int
    block_size: int

    def as_dict(self) -> Dict[str, int]:
        """Return the dimensions as a plain dict (handy for checkpoints)."""
        return dict(
            n_embd=self.n_embd,
            n_head=self.n_head,
            n_layer=self.n_layer,
            block_size=self.block_size,
        )


@dataclass
class TrainingConfig:
    """Optimization / training-loop hyperparameters (notebook Sections 7-8)."""

    dropout: float = 0.2
    batch_size: int = 64
    max_iters: int = 5000
    max_lr: float = 3e-4
    warmup_iters: int = 200
    eval_interval: int = 250
    eval_iters: int = 50
    weight_decay: float = 0.1
    grad_clip: float = 1.0


@dataclass
class ExperimentConfig:
    """Everything needed to reproduce a single training run."""

    name: str
    model: ModelConfig
    training: TrainingConfig = field(default_factory=TrainingConfig)
    pos_type: str = "learned"
    activation: str = "gelu"

    def to_dict(self) -> Dict[str, Any]:
        """Return a YAML-serializable snapshot of this config.

        Mirrors the structure of the ``configs/*.yaml`` files so a snapshot can
        be round-tripped back through :func:`load_config`.
        """
        return {
            "name": self.name,
            "model": self.model.as_dict(),
            "training": asdict(self.training),
            "pos_type": self.pos_type,
            "activation": self.activation,
        }


def load_config(path: str | Path = DEFAULT_CONFIG) -> ExperimentConfig:
    """Load and validate an :class:`ExperimentConfig` from a YAML file.

    Args:
        path: Path to a YAML config (defaults to ``configs/mini.yaml``).

    Returns:
        A fully populated :class:`ExperimentConfig`.

    Raises:
        FileNotFoundError: If the config file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}\n"
            f"Available configs live in {CONFIGS_DIR}."
        )

    with open(path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f)

    model = ModelConfig(**raw["model"])
    training = TrainingConfig(**raw.get("training", {}))
    return ExperimentConfig(
        name=raw.get("name", path.stem),
        model=model,
        training=training,
        pos_type=raw.get("pos_type", "learned"),
        activation=raw.get("activation", "gelu"),
    )

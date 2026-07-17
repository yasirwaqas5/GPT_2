"""Part C experiments: controlled ablations and parameter comparison.

These are intentionally kept out of the default ``python train.py`` flow and
run via ``python train.py --ablation`` so that day-to-day training stays fast
and focused. The notebook remains the complete engineering report.
"""

from experiments.ablations import run_all_ablations
from experiments.param_comparison import run_param_comparison

__all__ = ["run_all_ablations", "run_param_comparison"]

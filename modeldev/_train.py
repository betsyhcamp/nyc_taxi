"""Every ``fcstnyctaxi`` name and Train config path that ``modeldev`` uses."""

from pathlib import Path

from fcstnyctaxi.core.train.backtest_impl import (
    BacktestOutputs,
    MalformedForecastError,
    compute_backtest_outputs,
)
from fcstnyctaxi.core.train.evaluate_impl import (
    GLOBAL_TIER,
    Benchmark,
    EvaluateOutputs,
    compute_evaluate_outputs,
)
from fcstnyctaxi.core.train.final_fit_impl import _require_written_model
from fcstnyctaxi.lib.column_checks import trim_to_allowlist
from fcstnyctaxi.lib.config.bindings import train_modeling_bindings
from fcstnyctaxi.lib.config.composition import (
    _check_cross_field,
    _check_no_dropped_keys,
    _deep_merge,
    compose_config,
    merge_configs,
)
from fcstnyctaxi.lib.config.loading import _load_config_file
from fcstnyctaxi.lib.fold_metrics import METRIC_NAMES, RELATIVE_METRIC_FNS
from fcstnyctaxi.lib.origin_modeling_table.builders import enumerate_origins
from fcstnyctaxi.lib.period_utils import (
    derive_start_months,
    generate_origins_for_periods,
    last_complete_actual_month,
)
from fcstnyctaxi.schemas.config.train import (
    EvaluationPeriods,
    Tiering,
    TrainModelingConfig,
    Weighting,
)
from fcstnyctaxi.schemas.run_outputs import JOIN_KEYS, PANEL_REQUIRED_COLUMNS

TRAIN_MODELS_HOME = "fcstnyctaxi.models"
"""The package holding Train's callables on the pipeline contract."""

# Relative to config_dir, as in fcstnyctaxi/lib/config/bindings.py; a move there
# raises FileNotFoundError in resolve_study.
DATA_FRAGMENT = Path("base/data.yaml")
BACKTEST_FRAGMENT = Path("train/backtest.yaml")

__all__ = [
    "BACKTEST_FRAGMENT",
    "DATA_FRAGMENT",
    "GLOBAL_TIER",
    "JOIN_KEYS",
    "METRIC_NAMES",
    "PANEL_REQUIRED_COLUMNS",
    "RELATIVE_METRIC_FNS",
    "TRAIN_MODELS_HOME",
    "BacktestOutputs",
    "Benchmark",
    "EvaluateOutputs",
    "EvaluationPeriods",
    "MalformedForecastError",
    "Tiering",
    "TrainModelingConfig",
    "Weighting",
    "_check_cross_field",
    "_check_no_dropped_keys",
    "_deep_merge",
    "_load_config_file",
    "_require_written_model",
    "compose_config",
    "compute_backtest_outputs",
    "compute_evaluate_outputs",
    "derive_start_months",
    "enumerate_origins",
    "generate_origins_for_periods",
    "last_complete_actual_month",
    "merge_configs",
    "train_modeling_bindings",
    "trim_to_allowlist",
]

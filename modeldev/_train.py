"""Every ``fcstnyctaxi`` name that ``modeldev`` uses."""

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
from fcstnyctaxi.lib.config.composition import (
    _check_cross_field,
    _check_no_dropped_keys,
    _deep_merge,
    merge_configs,
    save_config,
)
from fcstnyctaxi.lib.config.loading import _load_config_file
from fcstnyctaxi.lib.fold_metrics import METRIC_NAMES, RELATIVE_METRIC_FNS
from fcstnyctaxi.lib.origin_modeling_table.builders import enumerate_origins
from fcstnyctaxi.lib.period_utils import (
    derive_start_months,
    generate_origins_for_periods,
    last_complete_actual_month,
)
from fcstnyctaxi.lib.run_identity import mint_run_id
from fcstnyctaxi.lib.utils import get_project_root_dir, require_git_hash
from fcstnyctaxi.schemas.config.environment import StorageSettings
from fcstnyctaxi.schemas.config.train import (
    EvaluationPeriods,
    Tiering,
    Weighting,
)
from fcstnyctaxi.schemas.run_outputs import JOIN_KEYS, PANEL_REQUIRED_COLUMNS

TRAIN_MODELS_HOME = "fcstnyctaxi.models"
"""The package holding Train's callables on the pipeline contract."""

__all__ = [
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
    "StorageSettings",
    "Tiering",
    "Weighting",
    "_check_cross_field",
    "_check_no_dropped_keys",
    "_deep_merge",
    "_load_config_file",
    "_require_written_model",
    "compute_backtest_outputs",
    "compute_evaluate_outputs",
    "derive_start_months",
    "enumerate_origins",
    "get_project_root_dir",
    "generate_origins_for_periods",
    "last_complete_actual_month",
    "merge_configs",
    "mint_run_id",
    "require_git_hash",
    "save_config",
    "trim_to_allowlist",
]

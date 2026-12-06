"""Every ``fcstnyctaxi`` name and Train config path that ``modeldev`` uses."""

from pathlib import Path

from fcstnyctaxi.lib.config.bindings import train_modeling_bindings
from fcstnyctaxi.lib.config.composition import compose_config
from fcstnyctaxi.lib.config.loading import _load_config_file
from fcstnyctaxi.lib.fold_metrics import METRIC_NAMES, RELATIVE_METRIC_FNS
from fcstnyctaxi.schemas.config.train import (
    EvaluationPeriods,
    ModelSettings,
    TrainModelingConfig,
)
from fcstnyctaxi.schemas.run_outputs import ADDITIONAL_EXOG_REQUIRED_COLUMNS

TRAIN_MODELS_HOME = "fcstnyctaxi.models"
"""The package holding Train's callables on the pipeline contract."""

# Relative to config_dir, as in fcstnyctaxi/lib/config/bindings.py; a move there
# raises FileNotFoundError in resolve_study.
DATA_FRAGMENT = Path("base/data.yaml")
BACKTEST_FRAGMENT = Path("train/backtest.yaml")

__all__ = [
    "ADDITIONAL_EXOG_REQUIRED_COLUMNS",
    "BACKTEST_FRAGMENT",
    "DATA_FRAGMENT",
    "METRIC_NAMES",
    "RELATIVE_METRIC_FNS",
    "TRAIN_MODELS_HOME",
    "EvaluationPeriods",
    "ModelSettings",
    "TrainModelingConfig",
    "_load_config_file",
    "compose_config",
    "train_modeling_bindings",
]

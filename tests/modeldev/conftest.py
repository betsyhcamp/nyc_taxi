import copy
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from fcstnyctaxi.lib.utils import get_project_root_dir
from modeldev import study_config
from modeldev.study_config import StudyConfig, load_study_config

# reference_metrics is left to its default, which a test of the defaulted overlap needs.
_STUDY_CONFIG_YAML = """\
inputs:
  panel: gs://bucket/dev/feature/run_1/panel.parquet
  calendar: gs://bucket/dev/feature/run_1/calendar.parquet
  additional_exog: gs://bucket/dev/feature/run_1/additional_exog.parquet

model:
  name: stand_in
  fit_predict_callable: stand_in_models.delegating_fit_predict
  fit_callable: stand_in_models.delegating_fit
  features:
    exog_features:
      - fiscal_month
      - week_sin
    lags:
      - 1
      - 52
  fixed_hyperparameters:
    freq: W-SUN
    n_jobs: 1

benchmark:
  name: stand_in_benchmark
  fit_predict_callable: stand_in_models.mean_fit_predict
  features: {}
  fixed_hyperparameters:
    freq: W-SUN

search_space:
  alpha:
    type: float
    low: 0.001
    high: 1.0
    log: true
  depth:
    type: int
    low: 1
    high: 8

validation_periods:
  start_months:
    - 202501
    - 202502
    - 202503
  n_start_months: 3
  start_month_step: 1
  forecast_horizon_months: 2
test_periods:
  start_months:
    - 202505
  n_start_months: 1
  start_month_step: 1
  forecast_horizon_months: 2

objective:
  metric: wape
  horizon_weights:
    horizon_1: 1.0
    horizon_2: 1.0

sampler:
  name: tpe
  seed: 0
  constant_liar: true
  multivariate: true
  n_startup_trials: 5
pruner: wilcoxon
n_trials: 20
fold_artifacts: last_per_month
"""


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    """A copy of the repo's config tree, for tests that edit a Train layer."""
    copied = tmp_path / "config"
    shutil.copytree(get_project_root_dir() / "config", copied)
    return copied


@pytest.fixture
def study_config_yaml() -> str:
    """A valid study config file naming the delegating stand-in pair and a strict
    stand-in benchmark."""
    return _STUDY_CONFIG_YAML


@pytest.fixture
def load_study_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[str], StudyConfig]:
    """Load YAML text as a study config file, with the stand-ins' module among the
    callable homes."""
    monkeypatch.setattr(
        study_config,
        "CALLABLE_HOMES",
        (*study_config.CALLABLE_HOMES, "stand_in_models"),
    )

    def _load(text: str) -> StudyConfig:
        path = tmp_path / "study.yaml"
        path.write_text(text)
        return load_study_config(path)

    return _load


def _edited(text: str, edits: dict[str, Any]) -> str:
    """The YAML with each dotted path set to its value, written back as YAML text."""
    data = yaml.safe_load(text)
    for dotted, value in edits.items():
        *parents, leaf = dotted.split(".")
        node = data
        for key in parents:
            node = node[key]
        # A copy, or a later edit beneath this path would write into the caller's dict.
        node[leaf] = copy.deepcopy(value)
    return yaml.safe_dump(data, sort_keys=False)


@pytest.fixture
def load_variant(
    study_config_yaml: str, load_study_text: Callable[[str], StudyConfig]
) -> Callable[[dict[str, Any]], StudyConfig]:
    """Load the shared study config file with each dotted path set to its value."""

    def _load(edits: dict[str, Any]) -> StudyConfig:
        return load_study_text(_edited(study_config_yaml, edits))

    return _load

import copy
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from fcstnyctaxi.lib.utils import get_project_root_dir
from modeldev import study_config
from modeldev.evaluation import PreparedStudy, prepare_study
from modeldev.resolved_study import resolve_study
from modeldev.study_config import (
    GROUP_PROTOCOL_KEYS,
    STUDY_FILE_KEYS,
    StudyConfig,
    load_study_config,
)

# reference_metrics is left to its default, which a test of the defaulted overlap needs.
_GROUP_PROTOCOL_YAML = """\
inputs:
  panel: gs://bucket/dev/feature/run_1/panel.parquet
  calendar: gs://bucket/dev/feature/run_1/calendar.parquet

benchmark:
  name: stand_in_benchmark
  fit_predict_callable: stand_in_models.mean_fit_predict
  features: {}
  fixed_hyperparameters:
    freq: W-SUN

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

data:
  freq: W-SUN
  id_col: unique_id
  date_col: ds
  target_col: y
tiering:
  trailing_weeks: 52
  tier_labels:
    - very_low
    - low
    - middle
    - high
    - very_high
weighting:
  trailing_weeks: 26
  dampening: cbrt

cross_validation:
  mode: explicit
evaluation:
  native:
    metrics:
      definitions:
        - name: mae
          callable: tsbricks.blocks.metrics.mae
          type: simple
  aggregated:
    metrics:
      definitions:
        - name: mae
          callable: tsbricks.blocks.metrics.mae
          type: simple
aggregation:
  calendar_source: null
  timestamp_col: ds
  period_col: fiscal_year_month
  agg_func: sum

storage:
  bucket_name: bucket
"""

_STUDY_FILE_YAML = """\
group_protocol: group_protocol.yaml
inputs:
  additional_exog: gs://bucket/dev/feature/run_1/additional_exog.parquet

model:
  name: stand_in
  fit_predict_callable: stand_in_models.delegating_fit_predict
  fit_callable: stand_in_models.delegating_fit
  features:
    exog_features:
      - fiscal_month
      - week_sin
      - weeks_in_month
    lags:
      - 1
      - 52
  fixed_hyperparameters:
    freq: W-SUN
    n_jobs: 1

search:
  space:
    alpha:
      type: float
      low: 0.001
      high: 1.0
      log: true
    depth:
      type: int
      low: 1
      high: 8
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
def group_protocol_yaml() -> str:
    """A valid group protocol naming a strict stand-in benchmark."""
    return _GROUP_PROTOCOL_YAML


@pytest.fixture
def study_file_yaml() -> str:
    """A valid study file naming the delegating stand-in pair and the protocol beside
    it."""
    return _STUDY_FILE_YAML


@pytest.fixture
def stand_in_homes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-ins' module among the callable homes."""
    monkeypatch.setattr(
        study_config,
        "CALLABLE_HOMES",
        (*study_config.CALLABLE_HOMES, "stand_in_models"),
    )


@pytest.fixture
def load_study_text(tmp_path: Path, stand_in_homes: None) -> Callable[..., StudyConfig]:
    """Write a study file and its group protocol side by side, and load the study."""

    def _load(
        study_text: str, protocol_text: str = _GROUP_PROTOCOL_YAML
    ) -> StudyConfig:
        (tmp_path / "group_protocol.yaml").write_text(protocol_text)
        path = tmp_path / "study.yaml"
        path.write_text(study_text)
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


def _owning_file(dotted: str) -> str:
    """The file whose key tuple holds a dotted edit's key: two segments for inputs."""
    segments = dotted.split(".")
    key = ".".join(segments[:2]) if segments[0] == "inputs" else segments[0]
    if key in GROUP_PROTOCOL_KEYS:
        return "protocol"
    assert key in STUDY_FILE_KEYS, f"{key} is in neither file's tuple"
    return "study"


def _routed(edits: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Dotted edits split by the file that holds each."""
    routed: dict[str, dict[str, Any]] = {"study": {}, "protocol": {}}
    for dotted, value in edits.items():
        routed[_owning_file(dotted)][dotted] = value
    return routed


@pytest.fixture
def load_variant(
    group_protocol_yaml: str,
    study_file_yaml: str,
    load_study_text: Callable[..., StudyConfig],
) -> Callable[[dict[str, Any]], StudyConfig]:
    """Load the shared study with each dotted path set to its value, in the file that
    holds it."""

    def _load(edits: dict[str, Any]) -> StudyConfig:
        routed = _routed(edits)
        return load_study_text(
            _edited(study_file_yaml, routed["study"]),
            _edited(group_protocol_yaml, routed["protocol"]),
        )

    return _load


# ================================================
# The shared data, shaped like Feature's outputs
#
# A 4-4-5 fiscal calendar from 2023-01 to 2025-12, so weeks_in_month varies, and a
# panel whose last complete month is 202508: two years of history before the shared
# study's first origin, with derived windows landing later than its listed ones.
# time_series_d starts after the first validation origin. The additional file holds
# the panel's keys, then every series over the weeks after the panel, as Feature
# publishes it.
# ================================================

_MONTH_SIZES = [4, 4, 5] * 12
_MONTHS = [year * 100 + month for year in (2023, 2024, 2025) for month in range(1, 13)]
_WEEKS = pd.date_range("2023-01-01", periods=sum(_MONTH_SIZES), freq="W-SUN")
_LAST_ACTUAL = pd.Timestamp("2025-08-31")
# Weekly level and first active week.
_SERIES = {
    "time_series_a": (1000.0, _WEEKS[0]),
    "time_series_b": (300.0, _WEEKS[0]),
    "time_series_c": (40.0, _WEEKS[0]),
    "time_series_d": (150.0, pd.Timestamp("2025-02-09")),
}


@dataclass(frozen=True)
class StudyData:
    panel: pd.DataFrame
    calendar: pd.DataFrame
    additional_exog: pd.DataFrame


def _calendar() -> pd.DataFrame:
    position = np.concatenate([np.arange(1, size + 1) for size in _MONTH_SIZES])
    sizes = np.repeat(_MONTH_SIZES, _MONTH_SIZES)
    year_month = np.repeat(_MONTHS, _MONTH_SIZES)
    return pd.DataFrame(
        {
            "ds": _WEEKS,
            "fiscal_year_month": year_month,
            "fiscal_month": year_month % 100,
            "fiscal_week_of_month": position,
            "weeks_in_month": sizes,
            "origin_month_fraction_elapsed": position / sizes,
            "count_workdays": 5,
        }
    )


def _panel() -> pd.DataFrame:
    """Levels on a five-week cycle, so neither stand-in forecast is exact."""
    weeks = _WEEKS[_WEEKS <= _LAST_ACTUAL]
    return pd.DataFrame(
        [
            {
                "unique_id": series,
                "ds": week,
                "y": level * (1 + 0.1 * (index % 5)),
                "feature_run_id": "run_1",
            }
            for series, (level, first) in _SERIES.items()
            for index, week in enumerate(weeks)
            if week >= first
        ]
    )


def _additional_exog(panel: pd.DataFrame) -> pd.DataFrame:
    future = pd.DataFrame({"ds": _WEEKS[_WEEKS > panel["ds"].max()]})
    frame = pd.concat(
        [
            panel[["unique_id", "ds"]],
            panel[["unique_id"]].drop_duplicates().merge(future, how="cross"),
        ],
        ignore_index=True,
    )
    angle = 2 * np.pi * frame["ds"].dt.dayofyear / 365.25
    return frame.assign(
        holiday_days_in_week=0, week_sin=np.sin(angle), week_cos=np.cos(angle)
    )


@pytest.fixture(scope="session")
def study_data() -> StudyData:
    """Feature-shaped inputs covering the shared study config's windows. Read-only."""
    panel = _panel()
    return StudyData(panel, _calendar(), _additional_exog(panel))


@pytest.fixture
def prepare_variant(
    load_variant: Callable[[dict[str, Any]], StudyConfig], study_data: StudyData
) -> Callable[..., PreparedStudy]:
    """Prepare the shared study config, edited as ``load_variant`` edits it, on the
    shared data or on frames given in its place."""

    def _prepare(edits: dict[str, Any], **frames: pd.DataFrame | None) -> PreparedStudy:
        config = load_variant(edits)
        inputs = {
            "panel": study_data.panel,
            "calendar": study_data.calendar,
            "additional_exog": study_data.additional_exog,
        } | frames
        return prepare_study(config, resolve_study(config), **inputs)

    return _prepare


@pytest.fixture
def local_study(
    tmp_path: Path, study_data: StudyData, stand_in_homes: None
) -> Callable[[dict[str, Any]], Path]:
    """The shared study written beside its data as Parquet, edited as ``load_variant``
    edits. An uncompressed panel makes a re-dump's hash differ from the file's."""
    study_data.panel.to_parquet(tmp_path / "panel.parquet", compression=None)
    study_data.calendar.to_parquet(tmp_path / "calendar.parquet")
    study_data.additional_exog.to_parquet(tmp_path / "additional_exog.parquet")
    local = {
        f"inputs.{name}": f"{name}.parquet"
        for name in ("panel", "calendar", "additional_exog")
    }

    def _write(edits: dict[str, Any]) -> Path:
        routed = _routed(local | edits)
        protocol = _edited(_GROUP_PROTOCOL_YAML, routed["protocol"])
        (tmp_path / "group_protocol.yaml").write_text(protocol)
        path = tmp_path / "study.yaml"
        path.write_text(_edited(_STUDY_FILE_YAML, routed["study"]))
        return path

    return _write


@pytest.fixture
def study_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A git repo with one commit and copies of the repo's dependency files, set as the
    project root. The copies are untracked, so they never make the tree dirty."""
    repo_root = get_project_root_dir()
    root = tmp_path / "root"
    root.mkdir()
    (root / "tracked.txt").write_text("original\n")
    for command in (
        ["git", "init", "-q"],
        ["git", "add", "tracked.txt"],
        # Identity per command, so the suite needs no global git config.
        ["git", "-c", "user.email=t@e.co", "-c", "user.name=T", "commit", "-qm", "i"],
    ):
        subprocess.run(command, cwd=root, check=True)
    for name in ("pyproject.toml", "uv.lock", ".python-version"):
        shutil.copyfile(repo_root / name, root / name)
    monkeypatch.setenv("PROJECT_ROOT", str(root))
    return root

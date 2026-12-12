"""A record's files and its comparable-group key: the contract any producer of
records follows."""

import dataclasses
import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from tsbricks.runner import dynamic_import

from modeldev._train import save_config
from modeldev.evaluation import (
    _CALENDAR_COLUMNS,
    Evaluation,
    PreparedStudy,
    _composed_config,
)
from modeldev.resolved_study import ResolvedStudy, study_config_hash
from modeldev.study_config import GROUP_PROTOCOL_KEYS

RECORD_FOLDERS = {"validation": "validation", "test": "sealed_test"}
"""Each window's record folder, under the study folder."""

# The protocol's settings, less where the inputs live and where a study uploads.
_PROTOCOL_KEYS = tuple(
    key
    for key in dict.fromkeys(dotted.split(".")[0] for dotted in GROUP_PROTOCOL_KEYS)
    if key not in ("inputs", "storage")
)


def _row(values: tuple[Any, ...]) -> str:
    """Timestamps in ISO form and every other value as ``repr``, tab-separated."""
    return "\t".join(
        value.isoformat() if isinstance(value, pd.Timestamp) else repr(value)
        for value in values
    )


def _data_hash(
    panel: pd.DataFrame,
    calendar: pd.DataFrame,
    start_months: dict[str, tuple[int, ...]],
    pairs: dict[str, tuple[dict[str, Any], ...]],
    horizon: int,
) -> str:
    """The rows every score reads, up to the last scored week; Python's own text
    form, since no library promises a stable one."""
    last = max(
        pd.Timestamp(pair["origin"]) + pd.Timedelta(weeks=pair["horizon"])
        for window_pairs in pairs.values()
        for pair in window_pairs
    )
    lines = [
        f"start_months {window} {' '.join(map(str, start_months[window]))}"
        for window in sorted(start_months)
    ]
    # float32 y holds its float64 widening's values, yet scores differently.
    lines += [f"horizon {horizon}", f"y_dtype {panel['y'].dtype}"]
    scored = panel[panel["ds"] <= last].sort_values(["unique_id", "ds"])
    columns = (scored[c].tolist() for c in ("unique_id", "ds", "y"))
    lines += map(_row, zip(*columns, strict=True))
    weeks = calendar[calendar["ds"] <= last].sort_values("ds")
    columns = (weeks[c].tolist() for c in _CALENDAR_COLUMNS)
    lines += map(_row, zip(*columns, strict=True))
    text = "".join(f"{line}\n" for line in lines)
    return f"sha256:{sha256(text.encode()).hexdigest()}"


def comparable_group_key(
    prepared: PreparedStudy, resolved: ResolvedStudy
) -> dict[str, str]:
    """Two hashes that records of one comparable group share: the protocol's and the
    data's, so a mismatch says which part differs.

    The protocol part covers the group protocol's settings and the averaging rule;
    the data part, the windows and the panel and calendar rows a score reads. Neither
    covers input locations, the bucket, or a study's own features and file.

    Args:
        prepared: ``prepare_study``'s result.
        resolved: ``resolve_study`` of the prepared config.

    Returns:
        dict[str, str]: ``{"protocol": "sha256:…", "data": "sha256:…"}``.
    """
    study = resolved.content["study"]
    protocol = {key: study[key] for key in _PROTOCOL_KEYS}
    protocol["averaging"] = resolved.content["objective"]["averaging"]
    return {
        "protocol": study_config_hash(protocol),
        "data": _data_hash(
            prepared.panel,
            prepared.calendar,
            prepared.start_months,
            prepared.pairs,
            prepared.config.validation_periods.forecast_horizon_months,
        ),
    }


def _write_fold_artifacts(
    record: Path, prepared: PreparedStudy, evaluation: Evaluation
) -> None:
    """Each kept fold's fitted values and saved model, in a folder made only when
    something goes in it."""
    save_callable = prepared.config.model.save_callable
    for origin, fold in (evaluation.backtest.fold_artifacts or {}).items():
        folder = record / "fold_artifacts" / origin.date().isoformat()
        if fold.fitted_values is not None:
            folder.mkdir(parents=True)
            fold.fitted_values.to_parquet(folder / "fitted_values.parquet", index=False)
        if save_callable is not None:
            # Made here, not by the save, as final_fit_impl does.
            (folder / "model").mkdir(parents=True)
            dynamic_import(save_callable)(fold.model, folder / "model")


def write_record(
    study_dir: Path,
    prepared: PreparedStudy,
    evaluation: Evaluation,
    *,
    window: Literal["validation", "test"],
    comparable_group: dict[str, str],
    started_at: datetime,
    finished_at: datetime,
) -> Path:
    """Write one configuration's scores on one whole window as a record.

    Train's backtest and evaluate files keep Train's names. ``manifest.json`` is
    written last, so a record whose writer fails reads as incomplete.

    Args:
        study_dir: The study folder.
        prepared: ``prepare_study``'s result.
        evaluation: The record call's result on ``window``.
        window: The window scored.
        comparable_group: ``comparable_group_key`` of the study.
        started_at: When the record call began.
        finished_at: When it ended.

    Raises:
        FileExistsError: If the window's record folder exists.

    Returns:
        Path: The record folder.
    """
    record = study_dir / RECORD_FOLDERS[window]
    record.mkdir(exist_ok=False)
    backtest = evaluation.backtest
    frames = {
        "monthly_series": backtest.monthly_series,
        "monthly_forecast_components": backtest.monthly_forecast_components,
        "raw_cv_forecasts": backtest.raw_cv_forecasts,
        **{
            field.name: getattr(evaluation.scores, field.name)
            for field in dataclasses.fields(evaluation.scores)
        },
        "fiscal_calendar": prepared.calendar,
        "benchmark_monthly_series": prepared.benchmark_monthly_series[window],
    }
    for name, frame in frames.items():
        frame.to_parquet(record / f"{name}.parquet", index=False)
    save_config(
        _composed_config(prepared, "model", {}, list(prepared.pairs[window])),
        record / "composed_config.yaml",
    )
    _write_fold_artifacts(record, prepared, evaluation)
    manifest = {
        "started_at": started_at.astimezone(UTC).isoformat(),
        "finished_at": finished_at.astimezone(UTC).isoformat(),
        "comparable_group": comparable_group,
        # generate_origins_for_periods deduplicates shared origins, so the composed
        # config cannot give these back.
        "start_months": list(prepared.start_months[window]),
    }
    # Renamed into place, so a failed write never leaves a manifest behind.
    partial = record / "manifest.json.partial"
    partial.write_text(json.dumps(manifest, indent=2) + "\n")
    partial.replace(record / "manifest.json")
    return record

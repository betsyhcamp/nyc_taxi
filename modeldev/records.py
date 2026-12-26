"""A record's files: the contract any producer of records follows."""

import dataclasses
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from tsbricks.runner import dynamic_import

from modeldev._train import save_config
from modeldev.evaluation import Evaluation, PreparedStudy, _composed_config

RECORD_FOLDERS = {"validation": "validation", "test": "sealed_test"}
"""Each window's record folder, under the study folder."""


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
        # generate_origins_for_periods deduplicates shared origins, so the composed
        # config cannot give these back.
        "start_months": list(prepared.start_months[window]),
    }
    # Renamed into place, so a failed write never leaves a manifest behind.
    partial = record / "manifest.json.partial"
    partial.write_text(json.dumps(manifest, indent=2) + "\n")
    partial.replace(record / "manifest.json")
    return record

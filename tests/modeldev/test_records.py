import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import stand_in_models
import yaml

from modeldev import evaluation
from modeldev._train import compute_backtest_outputs, save_config
from modeldev.evaluation import PreparedStudy, evaluate_configuration
from modeldev.records import write_record

PrepareVariant = Callable[..., PreparedStudy]

# A fixed run's model, returning fitted values and a model the stand-in save writes.
_FIXED_SAVING = {
    "model.fit_predict_callable": "stand_in_models.model_returning_fit_predict",
    "model.save_callable": "stand_in_models.save_one_file",
    "search": None,
}
_STARTED = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
_FINISHED = datetime(2026, 1, 5, 9, 4, tzinfo=UTC)


def _write(
    study_dir: Path, prepared: PreparedStudy, result: Any, window: str = "validation"
) -> Path:
    """Write the window's record."""
    return write_record(
        study_dir,
        prepared,
        result,
        window=window,
        started_at=_STARTED,
        finished_at=_FINISHED,
    )


@pytest.mark.parametrize(
    ("window", "folder", "months"),
    [
        ("validation", "validation", [202501, 202502, 202503]),
        ("test", "sealed_test", [202505]),
    ],
)
def test_a_record_reads_back_as_the_evaluation_and_preparation_it_was_given(
    prepare_variant: PrepareVariant,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    window: str,
    folder: str,
    months: list[int],
) -> None:
    """A record is read in place of a rerun, so each file must be what was scored."""
    prepared = prepare_variant(_FIXED_SAVING)
    received = []

    def _capturing(**kwargs: Any) -> Any:
        received.append(kwargs["cfg"])
        return compute_backtest_outputs(**kwargs)

    monkeypatch.setattr(evaluation, "compute_backtest_outputs", _capturing)
    result = evaluate_configuration(
        prepared, sampled={}, window=window, purpose="record"
    )

    record = _write(tmp_path, prepared, result, window)

    backtest, scores = result.backtest, result.scores
    frames = {
        "monthly_series": backtest.monthly_series,
        "monthly_forecast_components": backtest.monthly_forecast_components,
        "raw_cv_forecasts": backtest.raw_cv_forecasts,
        "per_series_comparison": scores.per_series_comparison,
        "fold_metrics": scores.fold_metrics,
        "period_metrics": scores.period_metrics,
        "summary_metrics": scores.summary_metrics,
        "fiscal_calendar": prepared.calendar,
        "benchmark_monthly_series": prepared.benchmark_monthly_series[window],
    }
    assert record == tmp_path / folder
    for name, frame in frames.items():
        pd.testing.assert_frame_equal(
            pd.read_parquet(record / f"{name}.parquet"), frame
        )
    assert len(received) == 1
    save_config(received[0], tmp_path / "received.yaml")
    assert (record / "composed_config.yaml").read_bytes() == (
        tmp_path / "received.yaml"
    ).read_bytes()
    saved = yaml.safe_load((record / "composed_config.yaml").read_text())
    assert saved["cross_validation"]["forecast_origins"] == list(prepared.pairs[window])
    assert backtest.fold_artifacts
    for origin, fold in backtest.fold_artifacts.items():
        folder = record / "fold_artifacts" / origin.date().isoformat()
        written = pd.read_parquet(folder / "fitted_values.parquet")
        pd.testing.assert_frame_equal(written, fold.fitted_values)
        assert (folder / "model" / "model.txt").read_text() == repr(sorted(fold.model))
    manifest = json.loads((record / "manifest.json").read_text())
    assert manifest["start_months"] == months
    assert manifest["started_at"] == "2026-01-05T09:00:00+00:00"
    assert manifest["finished_at"] == "2026-01-05T09:04:00+00:00"


def _fail_on_the_save(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stand-in save runs out of disk."""

    def _failing_save(model_obj: Any, model_dir: Path) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(stand_in_models, "save_one_file", _failing_save)


def _fail_while_writing_the_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    """The manifest's file is created, then the disk runs out."""
    write_text = Path.write_text

    def _failing_write_text(path: Path, *args: Any, **kwargs: Any) -> int:
        if path.name.startswith("manifest.json"):
            path.touch()
            raise OSError("no space left on device")
        return write_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", _failing_write_text)


@pytest.mark.parametrize("fail", [_fail_on_the_save, _fail_while_writing_the_manifest])
def test_a_record_whose_writer_fails_has_no_manifest(
    prepare_variant: PrepareVariant,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fail: Callable[[pytest.MonkeyPatch], None],
) -> None:
    """A record without its manifest reads as incomplete, never as a finished score."""
    prepared = prepare_variant(_FIXED_SAVING)
    result = evaluate_configuration(
        prepared, sampled={}, window="validation", purpose="record"
    )
    fail(monkeypatch)

    with pytest.raises(OSError, match="no space left"):
        _write(tmp_path, prepared, result)

    assert (tmp_path / "validation").is_dir()
    assert not (tmp_path / "validation" / "manifest.json").exists()


def test_folds_that_returned_nothing_and_no_save_leave_no_fold_folder(
    prepare_variant: PrepareVariant, tmp_path: Path
) -> None:
    """A fold folder holds what the callable returned, so an empty one would mislead."""
    prepared = prepare_variant({"search": None})
    result = evaluate_configuration(
        prepared, sampled={}, window="validation", purpose="record"
    )

    record = _write(tmp_path, prepared, result)

    assert prepared.config.search is None
    assert result.backtest.fold_artifacts
    assert prepared.config.model.save_callable is None
    assert not (record / "fold_artifacts").exists()
    assert (record / "manifest.json").exists()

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
from modeldev.records import comparable_group_key, write_record
from modeldev.resolved_study import resolve_study

PrepareVariant = Callable[..., PreparedStudy]
Variant = tuple[dict[str, Any], dict[str, pd.DataFrame]]

# By hand from the shared 4-4-5 calendar starting 2023-01-01: test scores 202505 and
# 202506, and 202506's last week is 129 weeks in.
_LAST_SCORED_WEEK = pd.Timestamp("2025-06-22")


def _with_y_raised(panel: pd.DataFrame, week: str) -> pd.DataFrame:
    """The panel with every series' y raised by 1 in one week."""
    in_week = panel["ds"] == pd.Timestamp(week)
    assert in_week.any()
    return panel.assign(y=panel["y"].where(~in_week, panel["y"] + 1.0))


def _key_cases(data: Any) -> dict[str, tuple[Variant, Variant]]:
    """Each case's two variants, as ``prepare_variant``'s edits and frames."""
    panel, calendar, additional = data.panel, data.calendar, data.additional_exog
    shared: Variant = ({}, {})
    float32 = panel["y"].astype("float32")
    week = calendar["ds"] == pd.Timestamp("2025-02-09")
    edited_calendar = calendar.assign(
        origin_month_fraction_elapsed=calendar["origin_month_fraction_elapsed"].where(
            ~week, calendar["origin_month_fraction_elapsed"] + 0.01
        )
    )
    return {
        "model_features": (
            shared,
            ({"model.features.exog_features": ["fiscal_month", "week_sin"]}, {}),
        ),
        "additional_values": (
            shared,
            (
                {},
                {
                    "additional_exog": additional.assign(
                        week_sin=additional["week_sin"] * 2
                    )
                },
            ),
        ),
        "bucket": (shared, ({"storage.bucket_name": "other_bucket"}, {})),
        "input_location": (
            shared,
            ({"inputs.panel": "gs://bucket/dev/feature/run_2/panel.parquet"}, {}),
        ),
        "y_before_the_first_origin": (
            shared,
            ({}, {"panel": _with_y_raised(panel, "2024-06-02")}),
        ),
        "y_in_the_last_test_week": (
            shared,
            ({}, {"panel": _with_y_raised(panel, "2025-06-22")}),
        ),
        "y_float32_against_float64": (
            ({}, {"panel": panel.assign(y=float32.astype("float64"))}),
            ({}, {"panel": panel.assign(y=float32)}),
        ),
        "structural_calendar_column": (shared, ({}, {"calendar": edited_calendar})),
        "y_after_the_last_scored_week": (
            shared,
            ({}, {"panel": _with_y_raised(panel, "2025-06-29")}),
        ),
        "protocol_setting": (shared, ({"tiering.trailing_weeks": 26}, {})),
    }


@pytest.mark.parametrize(
    ("case", "protocol_changed", "data_changed"),
    [
        ("model_features", False, False),
        ("additional_values", False, False),
        ("bucket", False, False),
        ("input_location", False, False),
        ("y_before_the_first_origin", False, True),
        ("y_in_the_last_test_week", False, True),
        ("y_float32_against_float64", False, True),
        ("structural_calendar_column", False, True),
        ("y_after_the_last_scored_week", False, False),
        ("protocol_setting", True, False),
    ],
)
def test_the_key_changes_with_what_a_score_depends_on_and_nothing_else(
    prepare_variant: PrepareVariant,
    study_data: Any,
    case: str,
    protocol_changed: bool,
    data_changed: bool,
) -> None:
    """A key missing a scored input merges groups; one holding more splits them."""
    month_end = study_data.calendar.groupby("fiscal_year_month")["ds"].max()
    assert month_end[202506] == _LAST_SCORED_WEEK

    before, after = (
        comparable_group_key(prepared, resolve_study(prepared.config))
        for prepared in (
            prepare_variant(edits, **frames)
            for edits, frames in _key_cases(study_data)[case]
        )
    )

    assert (before["protocol"] != after["protocol"]) == protocol_changed
    assert (before["data"] != after["data"]) == data_changed


def test_a_calendar_edit_after_the_last_scored_week_leaves_the_data_key(
    prepare_variant: PrepareVariant, study_data: Any
) -> None:
    """A refreshed Feature run republishes later weeks, which must not split a group."""
    calendar = study_data.calendar
    later = calendar["ds"] == pd.Timestamp("2025-07-06")
    fraction = calendar["origin_month_fraction_elapsed"]
    edited = calendar.assign(origin_month_fraction_elapsed=fraction.where(~later, 0.9))

    before, after = (
        comparable_group_key(prepared, resolve_study(prepared.config))
        for prepared in (prepare_variant({}), prepare_variant({}, calendar=edited))
    )

    assert later.any() and fraction[later].iloc[0] != 0.9
    assert before["data"] == after["data"]


# A fixed run's model, returning fitted values and a model the stand-in save writes.
_FIXED_SAVING = {
    "model.fit_predict_callable": "stand_in_models.model_returning_fit_predict",
    "model.save_callable": "stand_in_models.save_one_file",
    "search": None,
}
_STARTED = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
_FINISHED = datetime(2026, 1, 5, 9, 4, tzinfo=UTC)


def _write(study_dir: Path, prepared: PreparedStudy, result: Any) -> Path:
    """Write the validation record with the study's own key."""
    return write_record(
        study_dir,
        prepared,
        result,
        window="validation",
        comparable_group=comparable_group_key(prepared, resolve_study(prepared.config)),
        started_at=_STARTED,
        finished_at=_FINISHED,
    )


def test_a_record_reads_back_as_the_evaluation_and_preparation_it_was_given(
    prepare_variant: PrepareVariant, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A record is read in place of a rerun, so each file must be what was scored."""
    prepared = prepare_variant(_FIXED_SAVING)
    received = []

    def _capturing(**kwargs: Any) -> Any:
        received.append(kwargs["cfg"])
        return compute_backtest_outputs(**kwargs)

    monkeypatch.setattr(evaluation, "compute_backtest_outputs", _capturing)
    result = evaluate_configuration(
        prepared, sampled={}, window="validation", purpose="record"
    )

    record = _write(tmp_path, prepared, result)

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
        "benchmark_monthly_series": prepared.benchmark_monthly_series["validation"],
    }
    for name, frame in frames.items():
        pd.testing.assert_frame_equal(
            pd.read_parquet(record / f"{name}.parquet"), frame
        )
    assert len(received) == 1
    save_config(received[0], tmp_path / "received.yaml")
    assert (record / "composed_config.yaml").read_bytes() == (
        tmp_path / "received.yaml"
    ).read_bytes()
    assert backtest.fold_artifacts
    for origin, fold in backtest.fold_artifacts.items():
        folder = record / "fold_artifacts" / origin.date().isoformat()
        written = pd.read_parquet(folder / "fitted_values.parquet")
        pd.testing.assert_frame_equal(written, fold.fitted_values)
        assert (folder / "model" / "model.txt").read_text() == repr(sorted(fold.model))
    manifest = json.loads((record / "manifest.json").read_text())
    assert manifest["comparable_group"] == comparable_group_key(
        prepared, resolve_study(prepared.config)
    )
    assert manifest["start_months"] == [202501, 202502, 202503]
    assert manifest["started_at"] == "2026-01-05T09:00:00+00:00"
    assert manifest["finished_at"] == "2026-01-05T09:04:00+00:00"


def test_a_record_whose_writer_fails_has_no_manifest(
    prepare_variant: PrepareVariant, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A record without its manifest reads as incomplete, never as a finished score."""
    prepared = prepare_variant(_FIXED_SAVING)
    result = evaluate_configuration(
        prepared, sampled={}, window="validation", purpose="record"
    )

    def _failing_save(model_obj: Any, model_dir: Path) -> None:
        raise OSError("no space left on device")

    monkeypatch.setattr(stand_in_models, "save_one_file", _failing_save)

    with pytest.raises(OSError, match="no space left"):
        _write(tmp_path, prepared, result)

    assert (tmp_path / "validation").is_dir()
    assert not (tmp_path / "validation" / "manifest.json").exists()


def test_a_test_record_saves_its_own_windows_origins_in_its_own_folder(
    prepare_variant: PrepareVariant, tmp_path: Path
) -> None:
    """The sealed test score must not carry validation's composition."""
    prepared = prepare_variant(_FIXED_SAVING)
    result = evaluate_configuration(
        prepared, sampled={}, window="test", purpose="record"
    )

    record = write_record(
        tmp_path,
        prepared,
        result,
        window="test",
        comparable_group=comparable_group_key(prepared, resolve_study(prepared.config)),
        started_at=_STARTED,
        finished_at=_FINISHED,
    )

    saved = yaml.safe_load((record / "composed_config.yaml").read_text())
    assert record == tmp_path / "sealed_test"
    assert saved["cross_validation"]["forecast_origins"] == list(prepared.pairs["test"])


def test_folds_that_returned_nothing_and_no_save_leave_no_fold_folder(
    prepare_variant: PrepareVariant, tmp_path: Path
) -> None:
    """A fold folder holds what the callable returned, so an empty one would mislead."""
    prepared = prepare_variant({"search": None})
    result = evaluate_configuration(
        prepared, sampled={}, window="validation", purpose="record"
    )

    record = _write(tmp_path, prepared, result)

    assert result.backtest.fold_artifacts
    assert prepared.config.model.save_callable is None
    assert not (record / "fold_artifacts").exists()
    assert (record / "manifest.json").exists()

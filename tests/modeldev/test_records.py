from collections.abc import Callable
from typing import Any

import pandas as pd
import pytest

from modeldev.evaluation import PreparedStudy
from modeldev.records import comparable_group_key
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

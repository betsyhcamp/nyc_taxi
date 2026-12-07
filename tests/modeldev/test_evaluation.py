import re
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import stand_in_models
import yaml

from fcstnyctaxi.lib.period_utils import derive_start_months
from fcstnyctaxi.lib.utils import get_project_root_dir
from modeldev._train import MalformedForecastError
from modeldev.evaluation import PreparedStudy, _backtest, prepare_study
from modeldev.resolved_study import ResolvedStudy, resolve_study
from modeldev.study_config import StudyConfig

LoadVariant = Callable[[dict[str, Any]], StudyConfig]
PrepareVariant = Callable[..., PreparedStudy]

_SAMPLED = {"alpha": 0.1, "depth": 3}


def _origins(prepared: PreparedStudy, window: str) -> list[pd.Timestamp]:
    """A window's origins, ascending."""
    return sorted(pd.Timestamp(pair["origin"]) for pair in prepared.pairs[window])


_REPO_CONFIG = get_project_root_dir() / "config"


def _prepare(
    config: StudyConfig, resolved: ResolvedStudy, study_data: Any
) -> PreparedStudy:
    """Prepare ``config`` on the shared data."""
    return prepare_study(
        config,
        resolved,
        study_data.panel,
        study_data.calendar,
        study_data.additional_exog,
    )


def _with_model(callable_name: str) -> dict[str, Any]:
    """Edits naming a stand-in fit-and-predict callable with no declared fit."""
    return {
        "model.fit_predict_callable": f"stand_in_models.{callable_name}",
        "model.fit_callable": None,
    }


def _first_fold_model(prepared: PreparedStudy) -> Any:
    """The model backtested on validation's first origin alone, as it returned it."""
    origin = _origins(prepared, "validation")[0]
    outputs = _backtest(
        prepared,
        block="model",
        sampled=_SAMPLED,
        window="validation",
        origins=frozenset({origin}),
        return_fold_artifacts="all",
    )
    return outputs.fold_artifacts[origin].model


def _set_layer_keys(path: Path, edits: dict[str, Any]) -> None:
    """Set each dotted key in a Train layer file, adding it when absent."""
    data = yaml.safe_load(path.read_text())
    for dotted, value in edits.items():
        *parents, leaf = dotted.split(".")
        node = data
        for key in parents:
            node = node[key]
        node[leaf] = value
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def _latest_per_target_month(
    origins: list[pd.Timestamp], calendar: pd.DataFrame
) -> frozenset[pd.Timestamp]:
    """Each horizon-1 target month's latest origin; that month holds the next week."""
    month_of = calendar.set_index("ds")["fiscal_year_month"]
    latest = {month_of[origin + pd.Timedelta(weeks=1)]: origin for origin in origins}
    return frozenset(latest.values())


def test_the_shared_data_prepares_with_what_the_tests_rely_on(
    prepare_variant: PrepareVariant, study_data: Any
) -> None:
    """A broken fixture would read as a broken check."""
    prepared = prepare_variant({})
    validation, test = _origins(prepared, "validation"), _origins(prepared, "test")
    late_start = study_data.panel.groupby("unique_id")["ds"].min().max()

    assert validation and test
    assert validation[-1] < test[0]
    assert validation[0] < late_start <= validation[-1]
    assert study_data.calendar["weeks_in_month"].nunique() > 1
    assert "feature_run_id" in study_data.panel
    assert "week_sin" in study_data.additional_exog
    assert "weeks_in_month" in prepared.config.model.features.exog_features


def test_a_resolved_study_of_another_config_is_refused(
    load_variant: LoadVariant, study_data: Any
) -> None:
    """Train's settings would come from a study other than the one run."""
    other = resolve_study(
        load_variant({"objective.metric": "wrmae_per_series"}), _REPO_CONFIG
    )

    with pytest.raises(ValueError, match=r"resolved\.content\['study'\] is not"):
        _prepare(load_variant({}), other, study_data)


def test_a_config_differing_only_in_n_trials_prepares(
    load_variant: LoadVariant, study_data: Any
) -> None:
    """A study extended with more trials is the same study."""
    resolved = resolve_study(load_variant({}), _REPO_CONFIG)

    _prepare(load_variant({"n_trials": 5}), resolved, study_data)


def test_a_config_holding_nan_prepares_against_its_own_resolved_study(
    load_variant: LoadVariant, study_data: Any
) -> None:
    """Two dumps holding NaN are never equal under ``==``."""
    edits = {"model.features.lags": [1, float("nan")]}
    resolved = resolve_study(load_variant(edits), _REPO_CONFIG)

    _prepare(load_variant(edits), resolved, study_data)


@pytest.mark.parametrize("block", ["model", "benchmark"])
def test_a_feature_in_no_input_is_refused_naming_the_field_and_each_inputs_columns(
    prepare_variant: PrepareVariant, study_data: Any, block: str
) -> None:
    """Only the study sees each input's full column list before trimming."""
    with pytest.raises(ValueError) as caught:
        prepare_variant({f"{block}.features.exog_features": ["unheld_feature"]})

    message = str(caught.value)
    assert f"{block}.features.exog_features names 'unheld_feature'" in message
    assert f"inputs.calendar holds {list(study_data.calendar.columns)}" in message
    assert (
        f"inputs.additional_exog holds {list(study_data.additional_exog.columns)}"
        in message
    )


def test_a_file_feature_with_no_file_given_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """The schema accepts it, not knowing which input holds the column."""
    with pytest.raises(ValueError, match="'week_sin', a column of no input"):
        prepare_variant({}, additional_exog=None)


def test_a_feature_in_both_inputs_is_refused_naming_each(
    prepare_variant: PrepareVariant, study_data: Any
) -> None:
    """The exogenous join would carry the column twice."""
    calendar = study_data.calendar.assign(week_sin=0.0)

    with pytest.raises(
        ValueError,
        match=r"'week_sin', a column of inputs\.calendar and inputs\.additional_exog",
    ):
        prepare_variant({}, calendar=calendar)


def test_the_panel_is_trimmed_of_feature_run_id(
    prepare_variant: PrepareVariant,
) -> None:
    """An untrimmed panel column reaches the model's training frame."""
    assert "feature_run_id" not in prepare_variant({}).panel


def test_a_structural_calendar_column_named_as_a_feature_reaches_the_model_once(
    prepare_variant: PrepareVariant,
) -> None:
    """``trim_to_allowlist`` keeps a column listed twice twice."""
    prepared = prepare_variant(_with_model("recording_fit_predict"))

    model = _first_fold_model(prepared)

    assert model["exog_columns"].count("weeks_in_month") == 1


def test_an_additional_file_no_feature_comes_from_is_dropped(
    prepare_variant: PrepareVariant, study_data: Any
) -> None:
    """An unused file's coverage must never refuse a study."""
    one_series = study_data.additional_exog[
        study_data.additional_exog["unique_id"] == "time_series_a"
    ]

    prepared = prepare_variant(
        {"model.features.exog_features": ["fiscal_month"]}, additional_exog=one_series
    )
    _backtest(
        prepared,
        block="model",
        sampled=_SAMPLED,
        window="validation",
        origins=None,
        return_fold_artifacts=None,
    )

    assert prepared.additional_exog is None


def test_the_prepared_tiering_and_weighting_are_the_resolved_studys(
    load_variant: LoadVariant, study_data: Any, config_dir: Path
) -> None:
    """Train's shipped values must not stand in for the resolved study's."""
    _set_layer_keys(
        config_dir / "train/modeling.yaml",
        {"tiering.trailing_weeks": 13, "weighting.trailing_weeks": 8},
    )

    config = load_variant({})
    prepared = _prepare(config, resolve_study(config, config_dir), study_data)

    assert prepared.tiering.trailing_weeks == 13
    assert prepared.weighting.trailing_weeks == 8


@pytest.mark.parametrize(
    ("edits", "test_anchor", "validation_anchor"),
    [
        ({}, None, None),
        ({"test_periods.start_months": None}, 202508, None),
        ({"validation_periods.start_months": None}, None, 202504),
        (
            {
                "validation_periods.start_months": None,
                "test_periods.start_months": None,
            },
            202508,
            202506,
        ),
        ({"validation_periods.start_months": None, "test_periods": None}, None, 202508),
    ],
    ids=[
        "both_listed",
        "test_derived",
        "validation_derived",
        "both_derived",
        "no_test",
    ],
)
def test_each_window_lists_or_derives_its_start_months_on_its_anchor(
    prepare_variant: PrepareVariant,
    study_data: Any,
    edits: dict[str, Any],
    test_anchor: int | None,
    validation_anchor: int | None,
) -> None:
    """Test derives on the last complete month, 202508; validation on the month before
    test's first."""
    prepared = prepare_variant(edits)
    config = prepared.config

    for window, periods, anchor in (
        ("validation", config.validation_periods, validation_anchor),
        ("test", config.test_periods, test_anchor),
    ):
        if periods is None:
            assert window not in prepared.start_months
            continue
        expected = (
            periods.start_months
            if anchor is None
            else derive_start_months(
                last_complete_actual_month=anchor,
                n_start_months=periods.n_start_months,
                start_month_step=periods.start_month_step,
                forecast_horizon_months=periods.forecast_horizon_months,
                calendar_df=study_data.calendar,
            )
        )
        assert prepared.start_months[window] == tuple(expected)


@pytest.mark.parametrize("field", ["validation_periods", "test_periods"])
def test_a_derivation_reaching_before_the_calendar_names_its_window(
    prepare_variant: PrepareVariant, field: str
) -> None:
    """``derive_start_months``' own message names no window."""
    with pytest.raises(ValueError, match=rf"^{field}: .*reaches calendar position"):
        prepare_variant({f"{field}.start_months": None, f"{field}.n_start_months": 40})


def test_a_listed_test_month_absent_from_the_calendar_is_refused_naming_test_periods(
    prepare_variant: PrepareVariant,
) -> None:
    """Validation's anchor is looked up only after test's month is known to exist."""
    with pytest.raises(ValueError, match=r"^test_periods: .*202701"):
        prepare_variant({"test_periods.start_months": [202701]})


@pytest.mark.parametrize(
    ("edits", "first_test_month", "covered_through"),
    [
        ({"test_periods.start_months": [202504]}, 202504, 202504),
        (
            {
                "validation_periods.start_months": [202505],
                "test_periods.start_months": None,
                "test_periods.n_start_months": 2,
                "test_periods.start_month_step": 4,
            },
            202503,
            202506,
        ),
    ],
    ids=["overlapping", "interleaved"],
)
def test_validation_must_end_before_test_begins(
    prepare_variant: PrepareVariant,
    edits: dict[str, Any],
    first_test_month: int,
    covered_through: int,
) -> None:
    """Interleaved windows share no origin, yet validation trains on test's actuals."""
    with pytest.raises(
        ValueError,
        match=rf"test_periods begins at {first_test_month}, .* validation_periods "
        rf"covers through {covered_through}, ",
    ):
        prepare_variant(edits)


@pytest.mark.parametrize("dotted", ["transformz", "cross_validation.step_szie"])
def test_a_misspelled_key_in_the_backtest_layer_is_refused(
    load_variant: LoadVariant, study_data: Any, config_dir: Path, dotted: str
) -> None:
    """tsbricks' schema accepts both and drops them silently."""
    _set_layer_keys(config_dir / "train/backtest.yaml", {dotted: 1})
    config = load_variant({})

    with pytest.raises(ValueError, match=rf"discarded \['{re.escape(dotted)}'\]"):
        _prepare(config, resolve_study(config, config_dir), study_data)


@pytest.mark.parametrize("policy", ["none", "last", "last_per_month", "all"])
def test_each_fold_policy_applies_to_each_windows_own_origins(
    prepare_variant: PrepareVariant, study_data: Any, policy: str
) -> None:
    """Test artifacts follow the same policy as validation's."""
    prepared = prepare_variant({"fold_artifacts": policy})

    for window in ("validation", "test"):
        origins = _origins(prepared, window)
        expected = {
            "none": None,
            "all": "all",
            "last": frozenset({origins[-1]}),
            "last_per_month": _latest_per_target_month(origins, study_data.calendar),
        }[policy]
        assert prepared.fold_artifact_origins[window] == expected


def test_explicit_fold_dates_go_to_the_window_holding_each(
    prepare_variant: PrepareVariant,
) -> None:
    """Each window takes its own dates, compared as timestamps."""
    base = prepare_variant({})
    chosen = {
        "validation": _origins(base, "validation")[2],
        "test": _origins(base, "test")[1],
    }

    prepared = prepare_variant(
        {"fold_artifacts": [origin.date() for origin in chosen.values()]}
    )

    assert prepared.fold_artifact_origins == {
        window: frozenset({origin}) for window, origin in chosen.items()
    }


def test_test_only_fold_dates_leave_validation_none(
    prepare_variant: PrepareVariant,
) -> None:
    """An empty set would be refused by the backtest as selecting no fold."""
    test_origin = _origins(prepare_variant({}), "test")[0]

    prepared = prepare_variant({"fold_artifacts": [test_origin.date()]})

    assert prepared.fold_artifact_origins["validation"] is None


def test_a_fold_date_in_no_window_is_refused_beside_a_known_one(
    prepare_variant: PrepareVariant,
) -> None:
    """A known date must not carry an unknown one through."""
    known = _origins(prepare_variant({}), "validation")[0].date()

    with pytest.raises(
        ValueError, match=r"fold_artifacts names \['2024-06-02'\], which are origins"
    ):
        prepare_variant({"fold_artifacts": [date(2024, 6, 2), known]})


def test_an_empty_origin_subset_is_refused(prepare_variant: PrepareVariant) -> None:
    """An empty subset would run no fold."""
    with pytest.raises(ValueError, match="origins is empty"):
        _backtest(
            prepare_variant({}),
            block="model",
            sampled=_SAMPLED,
            window="validation",
            origins=frozenset(),
            return_fold_artifacts=None,
        )


def test_an_origin_subset_reaching_outside_its_window_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """One in-window origin must not carry an unknown one through."""
    prepared = prepare_variant({})
    outside = _origins(prepared, "test")[0]

    with pytest.raises(
        ValueError, match=rf"{outside.date()}.*not origins of the validation window"
    ):
        _backtest(
            prepared,
            block="model",
            sampled=_SAMPLED,
            window="validation",
            origins=frozenset({_origins(prepared, "validation")[0], outside}),
            return_fold_artifacts=None,
        )


def test_a_model_frequency_other_than_the_datas_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """The model would be fit at a frequency the panel does not carry."""
    with pytest.raises(ValueError, match="model.hyperparameters.freq is 'W-SAT'"):
        prepare_variant({"model.fixed_hyperparameters.freq": "W-SAT"})


def test_a_malformed_forecast_in_a_study_backtest_is_refused_naming_its_origin(
    prepare_variant: PrepareVariant,
) -> None:
    """The monthly rollup would score the omitted series as zero."""
    origin = _origins(prepare_variant({}), "validation")[0]

    with pytest.raises(MalformedForecastError, match=f"origin {origin.date()}"):
        prepare_variant(_with_model("omitting_fit_predict"))


def test_a_model_editing_its_lags_leaves_the_next_calls_lags_unchanged(
    prepare_variant: PrepareVariant,
) -> None:
    """``merge_configs`` hands the model the config's own list."""
    prepared = prepare_variant(_with_model("lag_appending_fit_predict"))

    received = [_first_fold_model(prepared)["lags"] for _ in range(2)]

    assert received[1] == received[0]


def test_the_benchmarks_monthly_series_covers_exactly_each_windows_origins(
    prepare_variant: PrepareVariant,
) -> None:
    """Evaluate refuses a call origin the benchmark's series lacks."""
    prepared = prepare_variant({})

    for window in ("validation", "test"):
        series = prepared.benchmark_monthly_series[window]
        assert set(series["forecast_origin_date"]) == set(_origins(prepared, window))


def test_a_preflight_failure_leaves_the_benchmark_unfitted(
    prepare_variant: PrepareVariant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model that cannot run must fail before the benchmark costs anything."""
    monkeypatch.setattr(stand_in_models, "RECEIVED", [])
    counting = {"benchmark.fit_predict_callable": "stand_in_models.logging_fit_predict"}

    with pytest.raises(ValueError, match="never called model.fit_callable"):
        prepare_variant(
            counting
            | {"model.fit_predict_callable": "stand_in_models.fit_skipping_fit_predict"}
        )
    calls_after_refusal = len(stand_in_models.RECEIVED)
    prepare_variant(counting)

    assert calls_after_refusal == 0
    assert stand_in_models.RECEIVED


def test_a_benchmark_forecast_fault_is_refused_naming_the_benchmark(
    prepare_variant: PrepareVariant,
) -> None:
    """The model's preflight has passed, so the message must say which block failed."""
    with pytest.raises(
        MalformedForecastError,
        match=r"^benchmark\.fit_predict_callable '[\w.]+omitting_fit_predict'",
    ):
        prepare_variant(
            {"benchmark.fit_predict_callable": "stand_in_models.omitting_fit_predict"}
        )

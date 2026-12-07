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
from modeldev._train import (
    GLOBAL_TIER,
    MalformedForecastError,
    compute_evaluate_outputs,
)
from modeldev.evaluation import (
    PreparedStudy,
    _backtest,
    evaluate_configuration,
    prepare_study,
)
from modeldev.resolved_study import ResolvedStudy, resolve_study
from modeldev.study_config import StudyConfig

LoadVariant = Callable[[dict[str, Any]], StudyConfig]
PrepareVariant = Callable[..., PreparedStudy]

_SAMPLED = {"alpha": 0.1, "depth": 3}
_RELATIVE = {"objective.metric": "wrmae_pooled", "reference_metrics": ["wape"]}
_WEIGHTED_3_TO_1 = {"objective.horizon_weights": {"horizon_1": 3.0, "horizon_2": 1.0}}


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


def _model_values(summary: pd.DataFrame, prepared: PreparedStudy) -> pd.Series:
    """The model's global objective-metric value per horizon."""
    config = prepared.config
    rows = summary[
        (summary["model"] == config.model.name)
        & (summary["tier"] == GLOBAL_TIER)
        & (summary["metric"] == config.objective.metric)
    ]
    return rows.set_index("horizon")["value"]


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
    exog = study_data.additional_exog
    history = exog[exog["ds"] <= study_data.panel["ds"].max()]

    assert validation and test
    assert validation[-1] < test[0]
    assert validation[0] < late_start <= validation[-1]
    assert study_data.calendar["weeks_in_month"].nunique() > 1
    assert "feature_run_id" in study_data.panel
    assert "week_sin" in exog
    assert set(zip(history["unique_id"], history["ds"], strict=True)) == set(
        zip(study_data.panel["unique_id"], study_data.panel["ds"], strict=True)
    )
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


def test_editing_the_config_or_resolved_study_after_preparing_changes_nothing(
    load_variant: LoadVariant, study_data: Any
) -> None:
    """The prepared study must run what was prepared, whatever its caller does next."""
    config = load_variant(_with_model("recording_fit_predict"))
    resolved = resolve_study(config, _REPO_CONFIG)
    prepared = _prepare(config, resolved, study_data)

    def _run() -> tuple[list[int], float]:
        objective = evaluate_configuration(
            prepared, sampled=_SAMPLED, window="validation", purpose="trial"
        ).objective
        return _first_fold_model(prepared)["lags"], objective

    before = _run()
    config.model.features.model_extra["lags"].append(9)
    resolved.content["objective"]["horizon_weights"]["horizon_2"] = 0.0

    assert _run() == before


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


def _validation_backtest(prepared: PreparedStudy) -> pd.DataFrame:
    """The model's monthly series over the validation window."""
    return _backtest(
        prepared,
        block="model",
        sampled=_SAMPLED,
        window="validation",
        origins=None,
        return_fold_artifacts=None,
    ).monthly_series


def test_a_study_tiers_and_scores_with_the_resolved_studys_tier_labels(
    load_variant: LoadVariant, study_data: Any, config_dir: Path
) -> None:
    """Train's shipped labels must not stand in for the resolved study's."""
    labels = ["tier_one", "tier_two"]
    _set_layer_keys(config_dir / "train/modeling.yaml", {"tiering.tier_labels": labels})
    config = load_variant({})
    prepared = _prepare(config, resolve_study(config, config_dir), study_data)

    tiers = set(_validation_backtest(prepared)["tier"])
    scored = evaluate_configuration(
        prepared, sampled=_SAMPLED, window="validation", purpose="record"
    ).scores.fold_metrics

    assert tiers == set(labels)
    assert set(labels) <= set(scored["tier"])


def test_a_benchmark_receives_its_own_features(
    prepare_variant: PrepareVariant,
) -> None:
    """Handed the model's features, or none, it would be another benchmark."""
    prepare_variant(
        {
            "benchmark.fit_predict_callable": "stand_in_models.workday_fit_predict",
            "benchmark.features.exog_features": ["count_workdays"],
        }
    )


def test_a_study_weights_series_with_the_resolved_studys_weighting(
    load_variant: LoadVariant, study_data: Any, config_dir: Path
) -> None:
    """Train's shipped weighting must not stand in for the resolved study's."""
    config = load_variant({})
    shipped = _prepare(config, resolve_study(config, _REPO_CONFIG), study_data)
    _set_layer_keys(
        config_dir / "train/modeling.yaml",
        {"weighting.trailing_weeks": 4, "weighting.dampening": "sqrt"},
    )
    edited = _prepare(config, resolve_study(config, config_dir), study_data)

    weights = [
        _validation_backtest(prepared)["series_weight"].to_numpy()
        for prepared in (shipped, edited)
    ]

    assert len(weights[0]) == len(weights[1])
    assert (weights[0] != weights[1]).any()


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
def test_each_fold_policy_keeps_each_windows_own_folds_on_a_record_call(
    prepare_variant: PrepareVariant, study_data: Any, policy: str
) -> None:
    """Test artifacts follow the same policy as validation's, checked by folds kept."""
    prepared = prepare_variant({"fold_artifacts": policy})

    for window in ("validation", "test"):
        origins = _origins(prepared, window)
        expected = {
            "none": set(),
            "all": set(origins),
            "last": {origins[-1]},
            "last_per_month": _latest_per_target_month(origins, study_data.calendar),
        }[policy]
        kept = evaluate_configuration(
            prepared, sampled=_SAMPLED, window=window, purpose="record"
        ).backtest.fold_artifacts
        assert set(kept or {}) == expected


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


def test_a_panel_with_no_history_at_validations_first_origin_is_refused(
    prepare_variant: PrepareVariant, study_data: Any
) -> None:
    """A model forecasting nothing from nothing passes, and trials skip the fold."""
    panel = study_data.panel[study_data.panel["ds"] >= pd.Timestamp("2025-01-05")]
    edits = _with_model("history_bound_fit_predict") | {
        "benchmark.fit_predict_callable": "stand_in_models.history_bound_fit_predict"
    }

    with pytest.raises(
        ValueError,
        match=r"validation_periods' earliest origin, 2024-12-22, precedes the panel's "
        r"first week, 2025-01-05",
    ):
        prepare_variant(edits, panel=panel)


def test_a_panel_starting_at_validations_first_origin_prepares(
    prepare_variant: PrepareVariant, study_data: Any
) -> None:
    """That fold trains on one week of every series present."""
    earliest = _origins(prepare_variant({}), "validation")[0]

    prepare_variant({}, panel=study_data.panel[study_data.panel["ds"] >= earliest])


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


def test_an_origins_value_is_the_same_in_its_whole_window_and_its_month_alone(
    prepare_variant: PrepareVariant, study_data: Any
) -> None:
    """A model editing its lags in one fold would change every later fold's forecast."""
    prepared = prepare_variant(_with_model("lag_counting_fit_predict"))
    origins = _origins(prepared, "validation")
    month_of = study_data.calendar.set_index("ds")["fiscal_year_month"]
    target = {origin: month_of[origin + pd.Timedelta(weeks=1)] for origin in origins}
    # Not the last month, whose origins carry no weighted horizon_2.
    month = sorted(set(target.values()))[-2]
    month_origins = frozenset(o for o, m in target.items() if m == month)
    values = []

    for subset in (None, month_origins):
        rows = evaluate_configuration(
            prepared,
            sampled=_SAMPLED,
            window="validation",
            origins=subset,
            purpose="trial",
        ).per_origin
        at_origin = (rows["forecast_origin_date"] == max(month_origins)) & (
            rows["horizon"] == "horizon_1"
        )
        values.append(rows.loc[at_origin, "value"].item())

    assert values[0] == pytest.approx(values[1])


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


@pytest.mark.parametrize(
    ("edits", "purpose", "with_benchmark"),
    [({}, "trial", False), (_RELATIVE, "trial", True), ({}, "record", True)],
    ids=["absolute_trial", "relative_trial", "record"],
)
def test_purpose_and_objective_decide_what_is_scored(
    prepare_variant: PrepareVariant,
    edits: dict[str, Any],
    purpose: str,
    with_benchmark: bool,
) -> None:
    """A trial scores what the optimizer needs; a record, what a leaderboard shows."""
    prepared = prepare_variant(edits)
    config = prepared.config

    summary = evaluate_configuration(
        prepared, sampled=_SAMPLED, window="validation", purpose=purpose
    ).scores.summary_metrics

    models = {config.model.name} | (
        {config.benchmark.name} if with_benchmark else set()
    )
    metrics = {config.objective.metric} | (
        set(config.reference_metrics) if purpose == "record" else set()
    )
    assert set(summary["model"]) == models
    assert set(summary["metric"]) == metrics


@pytest.mark.parametrize("window", ["validation", "test"])
def test_a_record_call_keeps_exactly_its_windows_selection(
    prepare_variant: PrepareVariant, window: str
) -> None:
    """Checked on the folds returned: every origin would satisfy a check of "all"."""
    prepared = prepare_variant({})
    selection = prepared.fold_artifact_origins[window]

    evaluation = evaluate_configuration(
        prepared, sampled=_SAMPLED, window=window, purpose="record"
    )

    assert len(selection) < len(_origins(prepared, window))
    assert set(evaluation.backtest.fold_artifacts) == selection


def test_a_trial_keeps_no_fold_artifacts_even_under_all(
    prepare_variant: PrepareVariant,
) -> None:
    """A study of a hundred trials would hold every fold's model in memory."""
    evaluation = evaluate_configuration(
        prepare_variant({"fold_artifacts": "all"}),
        sampled=_SAMPLED,
        window="validation",
        purpose="trial",
    )

    assert not evaluation.backtest.fold_artifacts


@pytest.mark.parametrize(
    ("edits", "call", "match"),
    [
        ({}, {"window": "holdout"}, "window 'holdout' is not one of this study's"),
        ({"test_periods": None}, {"window": "test"}, "window 'test' is not one of"),
        ({}, {"window": "test"}, "A trial on the test window"),
        ({}, {"purpose": "final"}, "purpose must be one of"),
        ({}, {"sampled": {"alpha": 0.1}}, r"sampled names \['alpha'\]; it must"),
        (
            {},
            {"sampled": _SAMPLED | {"gamma": 1.0}},
            r"sampled names \['alpha', 'depth', 'gamma'\]; it must",
        ),
    ],
    ids=[
        "unknown_window",
        "no_test_window",
        "trial_on_test",
        "unknown_purpose",
        "missing",
        "added",
    ],
)
def test_a_call_no_study_runs_is_refused(
    prepare_variant: PrepareVariant,
    edits: dict[str, Any],
    call: dict[str, Any],
    match: str,
) -> None:
    """Refused before any fit, naming what was wrong."""
    with pytest.raises(ValueError, match=match):
        evaluate_configuration(
            prepare_variant(edits),
            **(
                {"sampled": _SAMPLED, "window": "validation", "purpose": "trial"} | call
            ),
        )


@pytest.mark.parametrize(
    ("purpose", "from_window", "match"),
    [
        ("record", "validation", "covers its whole window"),
        ("trial", "test", "not origins of the validation window"),
    ],
    ids=["record_call", "outside_the_window"],
)
def test_origins_are_refused_on_a_record_call_and_outside_the_window(
    prepare_variant: PrepareVariant, purpose: str, from_window: str, match: str
) -> None:
    """A record covers its window; a trial's subset stays inside it."""
    prepared = prepare_variant({})

    with pytest.raises(ValueError, match=match):
        evaluate_configuration(
            prepared,
            sampled=_SAMPLED,
            window="validation",
            origins=frozenset({_origins(prepared, from_window)[0]}),
            purpose=purpose,
        )


def test_the_objective_weights_the_models_own_horizon_values_normalized(
    prepare_variant: PrepareVariant,
) -> None:
    """Weights of 3 and 1 count as 0.75 and 0.25, and benchmark rows never count."""
    prepared = prepare_variant(_WEIGHTED_3_TO_1)

    evaluation = evaluate_configuration(
        prepared, sampled=_SAMPLED, window="validation", purpose="record"
    )

    values = _model_values(evaluation.scores.summary_metrics, prepared)
    assert evaluation.objective == pytest.approx(
        0.75 * values["horizon_1"] + 0.25 * values["horizon_2"]
    )
    assert evaluation.objective_by_horizon == pytest.approx(values.to_dict())


def test_two_sampled_values_give_the_objectives_of_their_own_forecasts(
    prepare_variant: PrepareVariant,
) -> None:
    """Each objective matches its sampled values' forecast, scored directly."""
    prepared = prepare_variant(_WEIGHTED_3_TO_1)
    objectives = []

    for alpha in (0.1, 0.5):
        sampled = {"alpha": alpha, "depth": 3}
        direct = _backtest(
            prepared,
            block="model",
            sampled=sampled,
            window="validation",
            origins=None,
            return_fold_artifacts=None,
        )
        values = _model_values(
            compute_evaluate_outputs(
                challenger_ms=direct.monthly_series,
                calendar_df=prepared.calendar,
                challenger_model=prepared.config.model.name,
                tier_labels=tuple(prepared.tiering.tier_labels),
                metric_names=(prepared.config.objective.metric,),
                benchmark=None,
            ).summary_metrics,
            prepared,
        )
        objective = evaluate_configuration(
            prepared, sampled=sampled, window="validation", purpose="trial"
        ).objective
        assert objective == pytest.approx(
            0.75 * values["horizon_1"] + 0.25 * values["horizon_2"]
        )
        objectives.append(objective)

    assert objectives[0] != objectives[1]


def test_a_call_on_the_last_validation_month_alone_is_refused_weighting_horizon_2(
    prepare_variant: PrepareVariant, study_data: Any
) -> None:
    """That month's origins reach no later month, so horizon 2 has no row."""
    prepared = prepare_variant({})
    origins = _origins(prepared, "validation")
    month_of = study_data.calendar.set_index("ds")["fiscal_year_month"]
    last_month = month_of[origins[-1] + pd.Timedelta(weeks=1)]

    with pytest.raises(ValueError, match="weights horizon_2, which no origin"):
        evaluate_configuration(
            prepared,
            sampled=_SAMPLED,
            window="validation",
            origins=frozenset(
                origin
                for origin in origins
                if month_of[origin + pd.Timedelta(weeks=1)] == last_month
            ),
            purpose="trial",
        )


def test_a_horizon_whose_every_fold_is_excluded_is_refused(
    prepare_variant: PrepareVariant, study_data: Any
) -> None:
    """A mean benchmark forecasts constant series exactly; WRMAE excludes each fold."""
    prepared = prepare_variant(_RELATIVE, panel=study_data.panel.assign(y=100.0))

    with pytest.raises(ValueError, match="wrmae_pooled at horizon_1 is nan"):
        evaluate_configuration(
            prepared, sampled=_SAMPLED, window="validation", purpose="trial"
        )


def test_an_infinite_horizon_value_is_refused(prepare_variant: PrepareVariant) -> None:
    """Finite weekly forecasts can still sum to an infinite month."""
    with pytest.raises(ValueError, match="wape at horizon_1 is inf"):
        evaluate_configuration(
            prepare_variant({}),
            sampled={"alpha": 1e305, "depth": 3},
            window="validation",
            purpose="trial",
        )


def test_a_relative_trial_on_an_origin_subset_scores_the_benchmark_there(
    prepare_variant: PrepareVariant,
) -> None:
    """Evaluate refuses a benchmark holding origins the model's rows lack."""
    prepared = prepare_variant(_RELATIVE)
    subset = frozenset(_origins(prepared, "validation")[:6])

    folds = evaluate_configuration(
        prepared, sampled=_SAMPLED, window="validation", origins=subset, purpose="trial"
    ).scores.fold_metrics

    benchmark = folds["model"] == prepared.config.benchmark.name
    assert set(folds.loc[benchmark, "forecast_origin_date"]) == subset


def test_per_origin_rows_describe_each_rows_target_month(
    prepare_variant: PrepareVariant, study_data: Any
) -> None:
    """horizon_1 rows carry the spine's position; a later month has none actualized."""
    prepared = prepare_variant({})

    rows = evaluate_configuration(
        prepared, sampled=_SAMPLED, window="validation", purpose="trial"
    ).per_origin

    first = rows[rows["horizon"] == "horizon_1"].set_index("forecast_origin_date")
    later = rows[rows["horizon"] != "horizon_1"]
    spine = prepared.origin_spine.set_index("forecast_origin_date")
    month_weeks = study_data.calendar.groupby("fiscal_year_month")[
        "weeks_in_month"
    ].max()
    assert not rows.duplicated(["forecast_origin_date", "horizon"]).any()
    assert set(first.index) == set(_origins(prepared, "validation"))
    for column in ("weeks_actualized", "weeks_in_month"):
        assert (first[column] == spine.loc[first.index, column]).all()
    assert len(later) and (later["weeks_actualized"] == 0).all()
    assert (
        later["weeks_in_month"] == later["predicted_fiscal_year_month"].map(month_weeks)
    ).all()


def test_evaluations_never_refit_the_benchmark(
    prepare_variant: PrepareVariant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its results depend only on what preparing the study fixes."""
    monkeypatch.setattr(stand_in_models, "RECEIVED", [])
    prepared = prepare_variant(
        {"benchmark.fit_predict_callable": "stand_in_models.logging_fit_predict"}
    )
    after_prepare = len(stand_in_models.RECEIVED)

    for _ in range(2):
        evaluate_configuration(
            prepared, sampled=_SAMPLED, window="validation", purpose="record"
        )

    assert after_prepare
    assert len(stand_in_models.RECEIVED) == after_prepare


def test_every_fold_of_a_trial_receives_the_sampled_values(
    prepare_variant: PrepareVariant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A trial scored with other values than it sampled would mislead the search."""
    prepared = prepare_variant(_with_model("logging_fit_predict"))
    monkeypatch.setattr(stand_in_models, "RECEIVED", [])

    evaluate_configuration(
        prepared,
        sampled={"alpha": 0.5, "depth": 5},
        window="validation",
        purpose="trial",
    )

    received = stand_in_models.RECEIVED
    assert [call["last_ds"] for call in received] == _origins(prepared, "validation")
    assert all((call["alpha"], call["depth"]) == (0.5, 5) for call in received)

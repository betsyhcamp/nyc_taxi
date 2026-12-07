"""Prepare a study's inputs once, then backtest configurations against them."""

import copy
import dataclasses
import functools
import math
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from modeldev._train import (
    GLOBAL_TIER,
    JOIN_KEYS,
    PANEL_REQUIRED_COLUMNS,
    RELATIVE_METRIC_FNS,
    BacktestOutputs,
    Benchmark,
    EvaluateOutputs,
    EvaluationPeriods,
    MalformedForecastError,
    Tiering,
    Weighting,
    _check_cross_field,
    _check_no_dropped_keys,
    _deep_merge,
    compute_backtest_outputs,
    compute_evaluate_outputs,
    derive_start_months,
    enumerate_origins,
    generate_origins_for_periods,
    last_complete_actual_month,
    merge_configs,
    trim_to_allowlist,
)
from modeldev.resolved_study import ResolvedStudy, canonical_json, study_content
from modeldev.study_config import StudyConfig, StudyModel

# What the study's code reads off the calendar: the backtest and evaluate read ds,
# fiscal_year_month and origin_month_fraction_elapsed; enumerate_origins all five.
_CALENDAR_COLUMNS = (
    "ds",
    "fiscal_year_month",
    "fiscal_week_of_month",
    "weeks_in_month",
    "origin_month_fraction_elapsed",
)

Block = Literal["model", "benchmark"]
Window = Literal["validation", "test"]
Purpose = Literal["trial", "record"]
FoldSelection = frozenset[pd.Timestamp] | Literal["all"] | None

_PURPOSES = ("trial", "record")


@dataclass(frozen=True)
class PreparedStudy:
    """A study's trimmed inputs and everything it fixes before the first fit.

    Every mapping keyed by window holds ``"validation"`` and, when the study has a
    test window, ``"test"``.
    """

    config: StudyConfig
    data_layer: dict[str, Any]
    backtest_layer: dict[str, Any]
    tiering: Tiering
    weighting: Weighting
    horizon_weights: dict[str, float]  # normalized, from the resolved study
    panel: pd.DataFrame
    calendar: pd.DataFrame
    additional_exog: pd.DataFrame | None
    start_months: dict[str, tuple[int, ...]]
    # generate_origins_for_periods' {"origin": ISO date, "horizon": weeks} dicts
    pairs: dict[str, tuple[dict[str, Any], ...]]
    fold_artifact_origins: dict[str, FoldSelection]
    origin_spine: pd.DataFrame  # enumerate_origins over the study's origins
    benchmark_monthly_series: dict[str, pd.DataFrame]


@dataclass(frozen=True)
class Evaluation:
    """One configuration's backtest and scores, and its objective."""

    backtest: BacktestOutputs  # weekly MAE in .metrics; fold artifacts on record calls
    scores: EvaluateOutputs  # with the benchmark's rows when it was scored
    objective: float
    objective_by_horizon: dict[str, float]
    # forecast_origin_date, horizon, predicted_fiscal_year_month, value,
    # weeks_actualized, weeks_in_month
    per_origin: pd.DataFrame


def _require_the_resolved_pair(config: StudyConfig, study: dict[str, Any]) -> None:
    """Canonical JSON, as the hash: ``==`` on two dumps fails for equal ``NaN``s."""
    if canonical_json(study) != canonical_json(study_content(config)):
        raise ValueError(
            "resolved.content['study'] is not this study config's: resolve the "
            "config being prepared."
        )


def _named_features(config: StudyConfig) -> list[str]:
    """Both blocks' features, in order, each once."""
    return list(
        dict.fromkeys(
            [
                *config.model.features.exog_features,
                *config.benchmark.features.exog_features,
            ]
        )
    )


def _require_features_present(
    config: StudyConfig, calendar: pd.DataFrame, additional_exog: pd.DataFrame | None
) -> None:
    """Each named feature is a column of exactly one input; only here are the
    inputs' full column lists known."""
    inputs = {"inputs.calendar": calendar}
    if additional_exog is not None:
        inputs["inputs.additional_exog"] = additional_exog
    columns = "; ".join(
        f"{name} holds {list(frame.columns)}" for name, frame in inputs.items()
    )
    for block in ("model", "benchmark"):
        settings: StudyModel = getattr(config, block)
        for feature in settings.features.exog_features:
            holders = [name for name, frame in inputs.items() if feature in frame]
            if len(holders) != 1:
                where = " and ".join(holders) or "no input"
                raise ValueError(
                    f"{block}.features.exog_features names {feature!r}, a column of "
                    f"{where}; a feature must be a column of exactly one. {columns}."
                )


def _trimmed_inputs(
    config: StudyConfig,
    panel: pd.DataFrame,
    calendar: pd.DataFrame,
    additional_exog: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """Each input cut to what a fit reads. A file no feature comes from becomes None,
    so its coverage never refuses a study."""
    features = _named_features(config)
    file_features = (
        [] if additional_exog is None else [f for f in features if f in additional_exog]
    )
    calendar_features = [f for f in features if f not in file_features]
    # dict.fromkeys: trim_to_allowlist keeps a column listed twice twice.
    calendar_columns = tuple(dict.fromkeys([*_CALENDAR_COLUMNS, *calendar_features]))
    return (
        trim_to_allowlist(panel, required=PANEL_REQUIRED_COLUMNS, frame_name="panel"),
        trim_to_allowlist(calendar, required=calendar_columns, frame_name="calendar"),
        None
        if not file_features
        else trim_to_allowlist(
            additional_exog,
            required=(*JOIN_KEYS, *file_features),
            frame_name="additional exogenous",
        ),
    )


def _resolve_window(
    field: str,
    periods: EvaluationPeriods,
    anchor: int,
    calendar: pd.DataFrame,
    last_complete: int,
) -> tuple[tuple[int, ...], tuple[dict[str, Any], ...]]:
    """A window's start months, listed or derived on ``anchor``, and its origin
    pairs. Errors are re-raised naming the window's field."""
    try:
        months = periods.start_months or derive_start_months(
            last_complete_actual_month=anchor,
            n_start_months=periods.n_start_months,
            start_month_step=periods.start_month_step,
            forecast_horizon_months=periods.forecast_horizon_months,
            calendar_df=calendar,
        )
        pairs = generate_origins_for_periods(
            start_months=months,
            forecast_horizon_months=periods.forecast_horizon_months,
            calendar_df=calendar,
            last_complete_actual_month=last_complete,
        )
    except ValueError as error:
        raise ValueError(f"{field}: {error}") from error
    return tuple(months), tuple(pairs)


def _origins(pairs: tuple[dict[str, Any], ...]) -> frozenset[pd.Timestamp]:
    return frozenset(pd.Timestamp(pair["origin"]) for pair in pairs)


def _require_validation_before_test(
    start_months: dict[str, tuple[int, ...]],
    pairs: dict[str, tuple[dict[str, Any], ...]],
    months: list[int],
    horizon: int,
) -> None:
    """Refuses overlapping windows and interleaved ones, whose validation folds would
    train on test's actuals."""
    last_validation = max(_origins(pairs["validation"]))
    first_test = min(_origins(pairs["test"]))
    if last_validation >= first_test:
        covered = months[months.index(start_months["validation"][-1]) + horizon - 1]
        raise ValueError(
            f"test_periods begins at {start_months['test'][0]}, its first origin "
            f"{first_test.date()}, and validation_periods covers through {covered}, "
            f"its last origin {last_validation.date()}; validation must end before "
            "test begins."
        )


def _require_history_at_the_first_origin(
    panel: pd.DataFrame, pairs: dict[str, tuple[dict[str, Any], ...]]
) -> None:
    """Training windows only grow and validation precedes test, so the earliest
    validation fold is the one with the least history."""
    earliest, first_week = min(_origins(pairs["validation"])), panel["ds"].min()
    if first_week > earliest:
        raise ValueError(
            f"validation_periods' earliest origin, {earliest.date()}, precedes the "
            f"panel's first week, {first_week.date()}, so that fold has no series to "
            "train on."
        )


def _hyperparameters(settings: StudyModel, sampled: dict[str, Any]) -> dict[str, Any]:
    """A block's feature arguments, fixed hyperparameters and sampled values, which
    the schema keeps disjoint."""
    return {**settings.features.arguments, **settings.fixed_hyperparameters, **sampled}


def _config_parts(
    data_layer: dict[str, Any],
    backtest_layer: dict[str, Any],
    fit_predict_callable: str,
    hyperparameters: dict[str, Any],
    pairs: list[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """What ``merge_configs`` composes, the later winning: Train's two layers, then
    the block's model and the call's origins."""
    return (
        {"data": data_layer},
        backtest_layer,
        {
            "model": {
                "fit_predict_callable": fit_predict_callable,
                "hyperparameters": hyperparameters,
            },
            "cross_validation": {"forecast_origins": pairs},
        },
    )


def _fold_selections(
    policy: str | list,
    window_origins: dict[str, frozenset[pd.Timestamp]],
    spine: pd.DataFrame,
) -> dict[str, FoldSelection]:
    """The study's ``fold_artifacts`` policy applied to each window's own origins;
    an empty selection is None."""
    if policy == "none":
        return dict.fromkeys(window_origins)
    if policy == "all":
        return dict.fromkeys(window_origins, "all")
    if policy == "last":
        return {window: frozenset({max(o)}) for window, o in window_origins.items()}
    if policy == "last_per_month":
        return {
            window: frozenset(
                spine[spine["forecast_origin_date"].isin(list(origins))]
                .groupby("target_month")["forecast_origin_date"]
                .max()
            )
            for window, origins in window_origins.items()
        }
    requested = {pd.Timestamp(day) for day in policy}
    unknown = sorted(requested.difference(*window_origins.values()))
    if unknown:
        raise ValueError(
            f"fold_artifacts names {[day.date().isoformat() for day in unknown]}, "
            "which are origins of no window."
        )
    return {
        window: frozenset(requested & origins) or None
        for window, origins in window_origins.items()
    }


def prepare_study(
    config: StudyConfig,
    resolved: ResolvedStudy,
    panel: pd.DataFrame,
    calendar: pd.DataFrame,
    additional_exog: pd.DataFrame | None,
) -> PreparedStudy:
    """Check and trim a study's inputs, and resolve everything it fixes before the
    first fit: its windows, origins and fold selections. Then preflight the model,
    and backtest the benchmark on each window.

    Train's settings come from ``resolved`` alone, so what runs is what was hashed.

    Args:
        config: The validated study config file.
        resolved: ``resolve_study`` of ``config``.
        panel: The weekly panel, ``unique_id``, ``ds`` and ``y`` at least.
        calendar: The fiscal calendar, holding the five columns the code reads
            and every calendar feature either block names.
        additional_exog: The additional exogenous file, or None.

    Raises:
        ValueError: If ``resolved`` is another config's; if a named feature is a
            column of no input or of both; on a missing input column; if a window's
            months cannot be derived or its origins built; if validation does not end
            before test begins; if the panel starts after validation's earliest
            origin; if Train's layers hold a key the backtest config
            would discard; if ``fold_artifacts`` names a date that is no origin;
            if the model fails its preflight (``run_preflight``); or if the
            benchmark's backtest fails, or a declared benchmark fit receives other
            settings (``backtest_the_benchmark_on_validation``).

    Returns:
        PreparedStudy: The trimmed inputs and the study's fixed choices.
    """
    # Copies, so a caller editing either later cannot change what the study runs.
    config = config.model_copy(deep=True)
    content = copy.deepcopy(resolved.content)
    _require_the_resolved_pair(config, content["study"])
    _require_features_present(config, calendar, additional_exog)
    panel, calendar, additional_exog = _trimmed_inputs(
        config, panel, calendar, additional_exog
    )

    last_complete = last_complete_actual_month(
        max_actual_date=panel["ds"].max(), calendar_df=calendar
    )
    months = sorted(calendar["fiscal_year_month"].astype("int64").unique().tolist())
    start_months: dict[str, tuple[int, ...]] = {}
    pairs: dict[str, tuple[dict[str, Any], ...]] = {}
    anchor = last_complete
    if config.test_periods is not None:
        start_months["test"], pairs["test"] = _resolve_window(
            "test_periods", config.test_periods, last_complete, calendar, last_complete
        )
        # Positions, never YYYYMM arithmetic. Test's origins exist, so its first
        # month is not the calendar's first.
        anchor = months[months.index(start_months["test"][0]) - 1]
    start_months["validation"], pairs["validation"] = _resolve_window(
        "validation_periods", config.validation_periods, anchor, calendar, last_complete
    )
    if config.test_periods is not None:
        _require_validation_before_test(
            start_months,
            pairs,
            months,
            config.validation_periods.forecast_horizon_months,
        )
    _require_history_at_the_first_origin(panel, pairs)

    layers = content["train_layers"]
    parts = _config_parts(
        layers["data"],
        layers["backtest"],
        config.model.fit_predict_callable,
        _hyperparameters(config.model, {}),
        list(pairs["validation"]),
    )
    _check_no_dropped_keys(
        functools.reduce(_deep_merge, parts, {}),
        merge_configs(*parts),
        "The study's BacktestConfig",
    )

    window_origins = {window: _origins(p) for window, p in pairs.items()}
    spine = enumerate_origins(calendar)
    spine = spine[
        spine["forecast_origin_date"].isin(
            list(frozenset().union(*window_origins.values()))
        )
    ].reset_index(drop=True)

    prepared = PreparedStudy(
        config=config,
        data_layer=layers["data"],
        backtest_layer=layers["backtest"],
        tiering=Tiering.model_validate(layers["tiering"]),
        weighting=Weighting.model_validate(layers["weighting"]),
        horizon_weights=content["objective"]["horizon_weights"],
        panel=panel,
        calendar=calendar,
        additional_exog=additional_exog,
        start_months=start_months,
        pairs=pairs,
        fold_artifact_origins=_fold_selections(
            config.fold_artifacts, window_origins, spine
        ),
        origin_spine=spine,
        benchmark_monthly_series={},
    )
    # Imported here: preflight imports _backtest from this module.
    from modeldev.preflight import backtest_the_benchmark_on_validation, run_preflight

    # First, so a model that cannot run fails before any benchmark fit.
    run_preflight(prepared)
    # Validation before test, so a benchmark refusing its settings fails before any
    # test fit.
    series = {"validation": backtest_the_benchmark_on_validation(prepared)}
    if "test" in pairs:
        series["test"] = _backtest(
            prepared,
            block="benchmark",
            sampled={},
            window="test",
            origins=None,
            return_fold_artifacts=None,
        )
    return dataclasses.replace(
        prepared,
        benchmark_monthly_series={
            window: outputs.monthly_series for window, outputs in series.items()
        },
    )


def _narrowed_pairs(
    pairs: tuple[dict[str, Any], ...],
    window: str,
    origins: frozenset[pd.Timestamp] | None,
) -> list[dict[str, Any]]:
    """A window's pairs, narrowed to ``origins`` when given, each of which must be
    one of the window's."""
    if origins is None:
        return list(pairs)
    if not origins:
        raise ValueError("origins is empty; name an origin, or pass None.")
    known = _origins(pairs)
    unknown = sorted((o for o in origins if o not in known), key=str)
    if unknown:
        raise ValueError(
            f"origins names {unknown[:5]}, which are not origins of the {window} "
            "window. Origins must be pd.Timestamp: a date or a string never matches."
        )
    return [pair for pair in pairs if pd.Timestamp(pair["origin"]) in origins]


def _backtest(
    prepared: PreparedStudy,
    *,
    block: Block,
    sampled: dict[str, Any],
    window: Window,
    origins: frozenset[pd.Timestamp] | None,
    return_fold_artifacts: FoldSelection,
) -> BacktestOutputs:
    """One block's backtest over a window's origins, refusing malformed forecasts."""
    settings: StudyModel = getattr(prepared.config, block)
    pairs = _narrowed_pairs(prepared.pairs[window], window, origins)
    cfg = merge_configs(
        *_config_parts(
            prepared.data_layer,
            prepared.backtest_layer,
            settings.fit_predict_callable,
            _hyperparameters(settings, sampled),
            pairs,
        )
    )
    _check_cross_field(cfg)
    try:
        return compute_backtest_outputs(
            cfg=cfg,
            tiering=prepared.tiering,
            weighting=prepared.weighting,
            ts_df=prepared.panel,
            calendar_df=prepared.calendar,
            additional_exog_df=prepared.additional_exog,
            exog_features=tuple(settings.features.exog_features),
            malformed_forecasts="refuse",
            return_fold_artifacts=return_fold_artifacts,
        )
    except MalformedForecastError as error:
        # The message names the origin; the study backtests two blocks.
        raise MalformedForecastError(
            f"{block}.fit_predict_callable {settings.fit_predict_callable!r}: {error}"
        ) from error


def _require_a_call(
    prepared: PreparedStudy,
    sampled: dict[str, Any],
    window: str,
    origins: frozenset[pd.Timestamp] | None,
    purpose: str,
) -> None:
    """Refuse a call no study runs, before any fit."""
    if window not in prepared.pairs:
        raise ValueError(
            f"window {window!r} is not one of this study's, {list(prepared.pairs)}."
        )
    if purpose not in _PURPOSES:
        raise ValueError(f"purpose must be one of {list(_PURPOSES)}, got {purpose!r}.")
    if purpose == "trial" and window == "test":
        raise ValueError(
            "A trial on the test window would tune on it; the test window scores a "
            "chosen configuration once, through a record call."
        )
    if purpose == "record" and origins is not None:
        raise ValueError("A record call covers its whole window; pass origins=None.")
    searched = prepared.config.search_space
    if set(sampled) != set(searched):
        raise ValueError(
            f"sampled names {sorted(sampled)}; it must name exactly the search "
            f"space's parameters, {sorted(searched)}."
        )


def _objective(
    summary: pd.DataFrame, model: str, metric: str, weights: dict[str, float]
) -> tuple[float, dict[str, float]]:
    """The weighted sum of the model's global value at each weighted horizon, and every
    horizon's value; summary rows already average each horizon over its origins."""
    rows = summary[
        (summary["model"] == model)
        & (summary["tier"] == GLOBAL_TIER)
        & (summary["metric"] == metric)
    ]
    by_horizon = dict(zip(rows["horizon"], rows["value"].astype(float), strict=True))
    for horizon in weights:
        if horizon not in by_horizon:
            raise ValueError(
                f"objective.horizon_weights weights {horizon}, which no origin of this "
                "call reaches, so the objective is undefined."
            )
        if not math.isfinite(by_horizon[horizon]):
            raise ValueError(
                f"{metric} at {horizon} is {by_horizon[horizon]}, so the objective is "
                "undefined; NaN means every fold was excluded."
            )
    return sum(by_horizon[h] * weight for h, weight in weights.items()), by_horizon


def _per_origin(
    fold_metrics: pd.DataFrame,
    model: str,
    metric: str,
    spine: pd.DataFrame,
    calendar: pd.DataFrame,
) -> pd.DataFrame:
    """The model's global value per origin and horizon. ``weeks_actualized`` describes
    the row's target month: the spine's on ``horizon_1``, 0 later."""
    rows = fold_metrics.loc[
        (fold_metrics["model"] == model)
        & (fold_metrics["tier"] == GLOBAL_TIER)
        & (fold_metrics["metric"] == metric),
        ["forecast_origin_date", "horizon", "predicted_fiscal_year_month", "value"],
    ].reset_index(drop=True)
    at_origin = spine.set_index("forecast_origin_date")
    # One row per month: the weekly calendar holds a month once per week.
    month_weeks = calendar.drop_duplicates("fiscal_year_month").set_index(
        "fiscal_year_month"
    )["weeks_in_month"]
    first = rows["horizon"] == "horizon_1"
    origin = rows["forecast_origin_date"]
    return rows.assign(
        weeks_actualized=origin.map(at_origin["weeks_actualized"]).where(first, 0),
        weeks_in_month=origin.map(at_origin["weeks_in_month"]).where(
            first, rows["predicted_fiscal_year_month"].map(month_weeks)
        ),
    )


def evaluate_configuration(
    prepared: PreparedStudy,
    *,
    sampled: dict[str, Any],
    window: Window,
    origins: frozenset[pd.Timestamp] | None = None,
    purpose: Purpose,
) -> Evaluation:
    """Backtest one configuration of the model on a window, and score it.

    ``purpose`` decides what is scored and kept. A trial scores the objective, against
    the benchmark only when the objective is relative, and keeps no fold artifacts. A
    record call covers the whole window, scores the objective and the reference
    metrics against the benchmark, and keeps the window's fold selection.

    Args:
        prepared: ``prepare_study``'s result.
        sampled: A value for each search space parameter, and nothing else.
        window: ``"validation"``, or ``"test"`` for a record call when the study
            has a test window.
        origins: For a trial, a subset of the window's origins as ``pd.Timestamp``;
            None for the whole window.
        purpose: ``"trial"`` or ``"record"``.

    Raises:
        ValueError: On an unknown window or purpose; on a trial on the test
            window; on ``origins`` with a record call; if ``sampled`` names other
            than the search space's parameters; on an empty subset or an origin
            outside the window; if the backtest fails, a malformed forecast
            included; or if a weighted horizon has no row or a non-finite value.

    Returns:
        Evaluation: The backtest, its scores, the objective and the per-origin rows.
    """
    _require_a_call(prepared, sampled, window, origins, purpose)
    config = prepared.config
    record = purpose == "record"
    backtest = _backtest(
        prepared,
        block="model",
        sampled=sampled,
        window=window,
        origins=origins,
        return_fold_artifacts=prepared.fold_artifact_origins[window]
        if record
        else None,
    )
    metric = config.objective.metric
    benchmark = None
    if record or metric in RELATIVE_METRIC_FNS:
        series = prepared.benchmark_monthly_series[window]
        if origins is not None:
            series = series[series["forecast_origin_date"].isin(list(origins))]
        benchmark = Benchmark(series, config.benchmark.name)
    scores = compute_evaluate_outputs(
        challenger_ms=backtest.monthly_series,
        calendar_df=prepared.calendar,
        challenger_model=config.model.name,
        tier_labels=tuple(prepared.tiering.tier_labels),
        metric_names=(metric, *config.reference_metrics) if record else (metric,),
        benchmark=benchmark,
    )
    objective, by_horizon = _objective(
        scores.summary_metrics, config.model.name, metric, prepared.horizon_weights
    )
    return Evaluation(
        backtest=backtest,
        scores=scores,
        objective=objective,
        objective_by_horizon=by_horizon,
        per_origin=_per_origin(
            scores.fold_metrics,
            config.model.name,
            metric,
            prepared.origin_spine,
            prepared.calendar,
        ),
    )

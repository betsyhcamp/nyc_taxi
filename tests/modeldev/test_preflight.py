from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import pandas as pd
import pytest
import stand_in_models

from modeldev._train import MalformedForecastError
from modeldev.evaluation import PreparedStudy

PrepareVariant = Callable[..., PreparedStudy]


def _with_wrapper(callable_name: str) -> dict[str, Any]:
    """Edits naming a stand-in wrapper of the shared config's declared fit."""
    return {"model.fit_predict_callable": f"stand_in_models.{callable_name}"}


def _saving(save_name: str) -> dict[str, Any]:
    """Edits naming a model-returning wrapper and a stand-in save callable."""
    return _with_wrapper("model_returning_fit_predict") | {
        "model.save_callable": f"stand_in_models.{save_name}"
    }


def _benchmark_pair(wrapper: str) -> dict[str, Any]:
    """Edits naming a benchmark wrapper of ``mean_fit``, its ``alpha`` fixed at 0.9."""
    return {
        "benchmark.fit_predict_callable": f"stand_in_models.{wrapper}",
        "benchmark.fit_callable": "stand_in_models.mean_fit",
        "benchmark.fixed_hyperparameters.alpha": 0.9,
    }


def test_a_benchmark_wrapper_withholding_its_settings_is_refused_before_test(
    prepare_variant: PrepareVariant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every comparison would be against the fit's defaults, not the benchmark's."""
    monkeypatch.setattr(stand_in_models, "RECEIVED", [])
    first_test = min(
        pd.Timestamp(p["origin"]) for p in prepare_variant({}).pairs["test"]
    )

    with pytest.raises(
        ValueError,
        match=r"^benchmark\.fit_callable 'stand_in_models\.mean_fit' received other "
        r"hyperparameters than the study's: missing \['alpha'\]",
    ):
        prepare_variant(_benchmark_pair("withholding_mean_fit_predict"))

    assert stand_in_models.RECEIVED
    assert all(call["last_ds"] < first_test for call in stand_in_models.RECEIVED)


def test_a_delegating_benchmark_pair_prepares(prepare_variant: PrepareVariant) -> None:
    """Its fit receives exactly the benchmark's settings on every call."""
    prepare_variant(_benchmark_pair("delegating_mean_fit_predict"))


def test_the_benchmark_fits_each_validation_origin_then_each_test_origin(
    prepare_variant: PrepareVariant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validation first, so a benchmark refusing its settings fails before test fits."""
    monkeypatch.setattr(stand_in_models, "RECEIVED", [])

    prepared = prepare_variant(
        {"benchmark.fit_predict_callable": "stand_in_models.logging_fit_predict"}
    )

    expected = [
        origin
        for window in ("validation", "test")
        for origin in sorted(pd.Timestamp(p["origin"]) for p in prepared.pairs[window])
    ]
    assert [call["last_ds"] for call in stand_in_models.RECEIVED] == expected


def test_a_delegating_pair_with_a_writing_save_callable_passes(
    prepare_variant: PrepareVariant,
) -> None:
    """The preflight keeps its own fold's model, whatever the study keeps."""
    prepare_variant(_saving("save_one_file"))


def test_a_wrapper_withholding_hyperparameters_equal_to_the_fits_defaults_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """Each trial would run the fit's defaults, whatever it sampled."""
    edits = _with_wrapper("withholding_fit_predict") | {
        "model.features.lags": None,
        "search.space.alpha.low": 0.1,
        "search.space.depth.low": 3,
    }

    with pytest.raises(
        ValueError, match=r"missing \['alpha', 'depth', 'lags', 'n_jobs'\], added \[\]"
    ):
        prepare_variant(edits)


def test_a_wrapper_adding_a_hardcoded_hyperparameter_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """A value the study never set would reach every trial."""
    edits = _with_wrapper("hardcoding_fit_predict") | {
        "model.fixed_hyperparameters": {"freq": "W-SUN"}
    }

    with pytest.raises(ValueError, match=r"added \['n_jobs'\], changed \[\]"):
        prepare_variant(edits)


def test_true_in_place_of_1_is_refused(prepare_variant: PrepareVariant) -> None:
    """``True == 1`` in Python, but the fit was handed something else."""
    with pytest.raises(ValueError, match=r"added \[\], changed \['n_jobs'\]"):
        prepare_variant(_with_wrapper("hardcoding_fit_predict"))


def test_a_wrapper_restoring_a_value_after_the_call_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """The fit ran with an extra lag, which a comparison after the run never sees."""
    with pytest.raises(ValueError, match=r"added \[\], changed \['lags'\]"):
        prepare_variant(_with_wrapper("lag_restoring_fit_predict"))


def test_a_fit_editing_its_own_lags_passes(prepare_variant: PrepareVariant) -> None:
    """It received the study's lags; what it does with them afterwards is its own."""
    prepare_variant(
        _with_wrapper("faithful_appending_fit_predict")
        | {"model.fit_callable": "stand_in_models.lag_appending_fit"}
    )


def test_a_value_canonical_json_cannot_write_is_refused_naming_it(
    prepare_variant: PrepareVariant,
) -> None:
    """A numpy integer raised a bare ``TypeError`` from the comparison."""
    with pytest.raises(ValueError, match=r"'depth'.*int64"):
        prepare_variant(_with_wrapper("numpy_depth_fit_predict"))


@pytest.mark.parametrize(
    "wrapper", ["first_fit_wrong_fit_predict", "second_fit_wrong_fit_predict"]
)
def test_every_call_of_the_declared_fit_is_checked(
    prepare_variant: PrepareVariant, wrapper: str
) -> None:
    """One faithful call must not vouch for another."""
    with pytest.raises(ValueError, match=r"changed \['n_jobs'\]"):
        prepare_variant(_with_wrapper(wrapper))


def test_a_wrapper_never_calling_its_declared_fit_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """Nothing would show the fit receives the study's hyperparameters."""
    with pytest.raises(ValueError, match="never called model.fit_callable"):
        prepare_variant(_with_wrapper("fit_skipping_fit_predict"))


def test_a_declared_fit_named_like_the_fit_the_wrapper_calls_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """The preflight would check the declared fit while trials run the wrapper's own."""
    with pytest.raises(
        ValueError, match="does not bind 'delegating_fit' to model.fit_callable"
    ):
        prepare_variant({"model.fit_callable": "stand_in_models.namesake_fit"})


def test_a_model_with_no_declared_fit_passes_without_a_recorder(
    prepare_variant: PrepareVariant,
) -> None:
    """A fit-and-predict callable with no fit half has nothing to record."""
    prepare_variant(
        {
            "model.fit_predict_callable": "stand_in_models.recording_fit_predict",
            "model.fit_callable": None,
        }
    )


def test_a_forecast_with_no_rows_is_refused(prepare_variant: PrepareVariant) -> None:
    """The monthly rollup would score every series as its month-to-date actuals."""
    with pytest.raises(MalformedForecastError, match="missing"):
        prepare_variant(_with_wrapper("empty_fit_predict"))


def test_a_declared_save_callable_with_no_model_returned_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """The record would have nothing to save."""
    with pytest.raises(ValueError, match="returned no model to save"):
        prepare_variant({"model.save_callable": "stand_in_models.save_one_file"})


@pytest.mark.parametrize("fold_artifacts", ["last_per_month", "none"])
def test_a_save_writing_nothing_is_refused_whatever_the_study_keeps(
    prepare_variant: PrepareVariant, fold_artifacts: str
) -> None:
    """Under ``none`` the study keeps no model, yet the save must still work."""
    with pytest.raises(
        ValueError,
        match=r"save_callable 'stand_in_models\.save_nothing': save wrote no file",
    ):
        prepare_variant(_saving("save_nothing") | {"fold_artifacts": fold_artifacts})


@pytest.mark.parametrize(
    ("edits", "outcome"),
    [
        ({}, nullcontext()),
        (
            {"model.fixed_hyperparameters.freq": "W-SAT"},
            pytest.raises(ValueError, match="freq"),
        ),
    ],
    ids=["pass", "refusal"],
)
def test_the_declared_fit_is_restored_after_the_preflight(
    prepare_variant: PrepareVariant,
    edits: dict[str, Any],
    outcome: AbstractContextManager[Any],
) -> None:
    """A recorder left in place would record every later fit."""
    fit = stand_in_models.delegating_fit

    with outcome:
        prepare_variant(edits)

    assert stand_in_models.delegating_fit is fit


def test_the_preflight_fits_validations_earliest_origin_at_each_searched_low(
    prepare_variant: PrepareVariant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first real fold, at values the search reaches; a float range on an integer
    parameter surfaces there."""
    monkeypatch.setattr(stand_in_models, "RECEIVED", [])

    prepared = prepare_variant(
        {
            "model.fit_predict_callable": "stand_in_models.logging_fit_predict",
            "model.fit_callable": None,
        }
    )

    space = prepared.config.search.space
    earliest = min(pd.Timestamp(p["origin"]) for p in prepared.pairs["validation"])
    assert stand_in_models.RECEIVED == [
        {"alpha": space["alpha"].low, "depth": space["depth"].low, "last_ds": earliest}
    ]


def test_a_study_with_no_search_block_prepares(prepare_variant: PrepareVariant) -> None:
    """A fixed run samples nothing, so its preflight runs on the study's own values."""
    prepared = prepare_variant({"search": None})

    assert prepared.config.search is None

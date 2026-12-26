import functools
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import pandas as pd
import pytest
import stand_in_models
import stand_in_wrapper

from modeldev.evaluation import PreparedStudy, prepare_study
from modeldev.study_config import StudyConfig

PrepareVariant = Callable[..., PreparedStudy]


def _with_wrapper(callable_name: str) -> dict[str, Any]:
    """Edits naming a stand-in wrapper of the shared config's declared fit."""
    return {"model.fit_predict_callable": f"stand_in_models.{callable_name}"}


def _saving(save_name: str) -> dict[str, Any]:
    """Edits naming a model-returning wrapper and a stand-in save callable."""
    return _with_wrapper("model_returning_fit_predict") | {
        "model.save_callable": f"stand_in_models.{save_name}"
    }


def test_the_benchmark_fits_each_validation_origin_then_each_test_origin(
    prepare_variant: PrepareVariant, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another order changes the scores of a benchmark sharing state across calls,
    such as a seeded random stream."""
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


def test_the_shipped_xgboost_pair_passes_the_forwarding_check(
    prepare_variant: PrepareVariant,
) -> None:
    """A faithful real wrapper, its fit defaulting many settings, must prepare."""
    module = "fcstnyctaxi.models.xgboost_weekly"
    prepare_variant(
        {
            "model.fit_predict_callable": f"{module}.xgboost_weekly",
            "model.fit_callable": f"{module}.xgboost_weekly_fit",
            "model.fixed_hyperparameters.n_estimators": 20,
            "search.space": {"max_depth": {"type": "int", "low": 2, "high": 6}},
        }
    )


def test_an_unchanged_nan_setting_passes_the_forwarding_check(
    prepare_variant: PrepareVariant,
) -> None:
    """NaN never equals itself, so only identity shows it reached the fit unchanged."""
    prepare_variant(
        {
            "model.fixed_hyperparameters.depth": float("nan"),
            "search.space": {"alpha": {"type": "float", "low": 0.01, "high": 1.0}},
        }
    )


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
        ValueError,
        match=r"model\.fit_callable 'stand_in_models\.delegating_fit' .*missing "
        r"\['alpha', 'depth', 'lags', 'n_jobs'\], added \[\]",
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


def test_a_wrapper_overriding_a_written_setting_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """The study would record n_jobs 1 while every fit ran 8 threads; a fixed run
    searches nothing, so the check must not depend on a search."""
    with pytest.raises(ValueError, match=r"added \[\], changed \['n_jobs'\]"):
        prepare_variant(_with_wrapper("hardcoding_fit_predict") | {"search": None})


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


@pytest.mark.parametrize(
    ("wrapper", "call", "changed"),
    [
        ("first_fit_wrong_fit_predict", "1 of 2", "n_jobs"),
        ("second_fit_wrong_fit_predict", "2 of 2", "n_jobs"),
        ("comparison_retrying_fit_predict", "1 of 1", "lags"),
    ],
)
def test_every_call_of_the_declared_fit_is_checked(
    prepare_variant: PrepareVariant, wrapper: str, call: str, changed: str
) -> None:
    """One faithful call must not vouch for another, nor a retry after a comparison
    that raised vouch for the settings every later fold runs."""
    with pytest.raises(
        ValueError,
        match=rf"on call {call}: missing \[\], added \[\], changed \['{changed}'\]",
    ):
        prepare_variant(_with_wrapper(wrapper))


def test_a_wrapper_never_calling_its_declared_fit_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """Nothing would show the fit receives the study's hyperparameters."""
    with pytest.raises(ValueError, match="never called model.fit_callable"):
        prepare_variant(_with_wrapper("fit_skipping_fit_predict"))


def test_a_declared_save_callable_with_no_model_returned_is_refused(
    prepare_variant: PrepareVariant,
) -> None:
    """The record would have nothing to save."""
    with pytest.raises(ValueError, match="returned no model to save"):
        prepare_variant({"model.save_callable": "stand_in_models.save_one_file"})


@pytest.mark.parametrize("fold_artifacts", ["all", "none"])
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
    """An observer left in place would see every later fit."""
    fit = stand_in_models.delegating_fit

    with outcome:
        prepare_variant(edits)

    assert stand_in_models.delegating_fit is fit


def test_a_fit_rebound_since_loading_is_refused_and_the_wrapper_left_as_it_was(
    load_variant: Callable[[dict[str, Any]], StudyConfig],
    study_data: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fit module reloaded after its wrapper's: the preflight would check the new fit
    and leave the wrapper calling it."""
    config = load_variant(
        {"model.fit_predict_callable": "stand_in_wrapper.other_module_fit_predict"}
    )
    original = stand_in_models.delegating_fit

    @functools.wraps(original)
    def reloaded_fit(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return original(*args, **kwargs)

    monkeypatch.setattr(stand_in_models, "delegating_fit", reloaded_fit)
    # Registered so the test undoes a rebinding it exists to catch.
    monkeypatch.setattr(stand_in_wrapper, "delegating_fit", original)

    with pytest.raises(ValueError, match="does not bind 'delegating_fit'"):
        prepare_study(
            config,
            panel=study_data.panel,
            calendar=study_data.calendar,
            additional_exog=study_data.additional_exog,
        )

    assert stand_in_wrapper.delegating_fit is original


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

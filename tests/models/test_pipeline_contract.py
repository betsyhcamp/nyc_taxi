import inspect
import sys
from typing import Any

import pandas as pd
import pytest
from tsbricks.runner import dynamic_import

from fcstnyctaxi.lib.config.loading import _load_config_file
from fcstnyctaxi.lib.utils import get_project_root_dir

# ================================================
# The pipeline callable contract, over every model Train ships
#
# Model-agnostic: the models come from config/train/models/*.yaml and modeling.yaml's
# model_settings, so a new model is checked without a line here.
# ================================================

_TRAIN_CONFIG_DIR = get_project_root_dir() / "config" / "train"
# The fit's structural parameters; the wrapper passes them under its own names.
_STRUCTURAL = ("train_df", "freq", "exog_df")


def _shipped_models() -> list[tuple[str, str, str | None]]:
    """(model, fit-predict path, fit path or None) for each shipped model config."""
    settings = _load_config_file(_TRAIN_CONFIG_DIR / "modeling.yaml")["model_settings"]
    return [
        (
            path.stem,
            _load_config_file(path)["model"]["fit_predict_callable"],
            settings[path.stem].get("fit_callable"),
        )
        for path in sorted((_TRAIN_CONFIG_DIR / "models").glob("*.yaml"))
    ]


_MODELS = _shipped_models()
_FITTED_MODELS = [model for model in _MODELS if model[2] is not None]
_IDS = [model for model, _, _ in _MODELS]
_FITTED_IDS = [model for model, _, _ in _FITTED_MODELS]


def test_the_shipped_configs_include_a_model_with_a_fit() -> None:
    """An empty parametrization skips rather than fails, leaving the check vacuous."""
    assert _FITTED_MODELS


@pytest.fixture
def train_df() -> pd.DataFrame:
    """A two-week panel; nothing here fits, so its values are never read."""
    return pd.DataFrame(
        {
            "unique_id": ["time_series_a", "time_series_a"],
            "ds": pd.date_range("2025-01-05", periods=2, freq="W-SUN"),
            "y": [1.0, 2.0],
        }
    )


class _Recorded(Exception):
    """Raised by the stand-in fit once it has recorded its arguments."""


@pytest.mark.parametrize(
    ("model", "wrapper_path", "fit_path"), _FITTED_MODELS, ids=_FITTED_IDS
)
def test_the_wrapper_hands_every_fit_tunable_to_the_fit(
    model: str,
    wrapper_path: str,
    fit_path: str,
    train_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wrapper that drops a tunable, or forgets **hyperparameters, tunes nothing."""
    wrapper, fit = dynamic_import(wrapper_path), dynamic_import(fit_path)
    sentinels = {
        name: object()
        for name in inspect.signature(fit).parameters
        if name not in _STRUCTURAL
    }
    received: dict[str, Any] = {}

    def _record(*args: Any, **kwargs: Any) -> None:
        # Bound, so a tunable passed positionally is seen; no defaults applied.
        received.update(inspect.signature(fit).bind(*args, **kwargs).arguments)
        raise _Recorded

    monkeypatch.setattr(sys.modules[wrapper.__module__], fit.__name__, _record)
    with pytest.raises(_Recorded):
        wrapper(train_df, 1, "W-SUN", **sentinels)

    assert sentinels
    assert {name: received.get(name) for name in sentinels} == sentinels

    # A tunable the wrapper sets itself would run unrecorded by any config.
    received.clear()
    with pytest.raises(_Recorded):
        wrapper(train_df, 1, "W-SUN")

    assert received.keys() & sentinels.keys() == set()


@pytest.mark.parametrize(("model", "wrapper_path", "fit_path"), _MODELS, ids=_IDS)
def test_a_misspelled_hyperparameter_raises_through_the_fit_and_predict_callable(
    model: str, wrapper_path: str, fit_path: str | None, train_df: pd.DataFrame
) -> None:
    """A config typo must stop the first fold, not run every backtest without it."""
    with pytest.raises(TypeError, match="max_detph"):
        dynamic_import(wrapper_path)(train_df, 1, "W-SUN", max_detph=2)


@pytest.mark.parametrize(("model", "wrapper_path", "fit_path"), _MODELS, ids=_IDS)
def test_every_model_endpoint_declares_no_var_keyword(
    model: str, wrapper_path: str, fit_path: str | None
) -> None:
    """The endpoint is where hyperparameters land, so a **kwargs there drops a typo;
    modeldev refuses to load a study naming a loose endpoint."""
    endpoint = dynamic_import(fit_path if fit_path is not None else wrapper_path)
    kinds = {
        parameter.kind for parameter in inspect.signature(endpoint).parameters.values()
    }

    assert inspect.Parameter.VAR_KEYWORD not in kinds

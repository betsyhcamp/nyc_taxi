"""A wrapper in its own module delegating to ``stand_in_models``' fit, as a study's
wrapper of a shipped fit does."""

from typing import Any

import pandas as pd
from stand_in_models import _repeat_last, delegating_fit


def other_module_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """``stand_in_models.delegating_fit_predict``, defined outside its fit's module."""
    model = delegating_fit(train_df, freq, exog_df=future_x_df, **hyperparameters)
    forecast = _repeat_last(model["train_df"], horizon, freq)
    return forecast.assign(ypred=forecast["ypred"] * (1 + model["alpha"]))

"""A copied wrapper module, defining its own fit under ``stand_in_models``' fit
name."""

from typing import Any

import pandas as pd
import stand_in_models


def delegating_fit(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """This module's own fit, named as ``stand_in_models.delegating_fit`` is."""
    return stand_in_models.delegating_fit(*args, **kwargs)


def delegating_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """Calls this module's ``delegating_fit``, not ``stand_in_models``'."""
    delegating_fit(train_df, freq, exog_df=future_x_df, **hyperparameters)
    return stand_in_models._repeat_last(train_df, horizon, freq)

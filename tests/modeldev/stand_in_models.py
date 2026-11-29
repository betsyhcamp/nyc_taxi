"""Package-free models on the pipeline contract, for tests of the study harness.

Resolved as the top-level module ``stand_in_models``: tests have no ``__init__.py``,
so pytest imports each test directory's modules by their bare names.
"""

from pathlib import Path
from typing import Any

import pandas as pd


def _repeat_last(train_df: pd.DataFrame, horizon: int, freq: str) -> pd.DataFrame:
    """Each series' last value, ``horizon`` steps on."""
    last = train_df.sort_values("ds").groupby("unique_id").tail(1)
    return pd.concat(
        pd.DataFrame(
            {
                "unique_id": row.unique_id,
                "ds": pd.date_range(row.ds, periods=horizon + 1, freq=freq)[1:],
                "ypred": row.y,
            }
        )
        for row in last.itertuples()
    ).reset_index(drop=True)


def delegating_fit(
    train_df: pd.DataFrame,
    freq: str,
    exog_df: pd.DataFrame | None = None,
    lags: list[int] | None = None,
    alpha: float = 0.1,
    depth: int = 3,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """A strict fit with two tunables, returning everything it was handed."""
    return {
        "train_df": train_df,
        "freq": freq,
        "exog_df": exog_df,
        "lags": lags,
        "alpha": alpha,
        "depth": depth,
        "n_jobs": n_jobs,
    }


def delegating_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """Fit through ``delegating_fit``, then repeat each series' last value."""
    model = delegating_fit(train_df, freq, exog_df=future_x_df, **hyperparameters)
    return _repeat_last(model["train_df"], horizon, freq)


def zero_shot_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    context_length: int = 64,
    revision: str = "main",
) -> pd.DataFrame:
    """A strict fit-and-predict with no fit half, as a pretrained model has."""
    return _repeat_last(
        train_df.groupby("unique_id").tail(context_length), horizon, freq
    )


def loose_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """A fit-and-predict with no fit half whose ``**kwargs`` swallows any name."""
    return _repeat_last(train_df, horizon, freq)


def threaded_fit(
    train_df: pd.DataFrame,
    freq: str,
    exog_df: pd.DataFrame | None = None,
    lags: list[int] | None = None,
    alpha: float = 0.1,
    depth: int = 3,
    n_jobs: int = 2,
) -> dict[str, Any]:
    """``delegating_fit`` with a thread count that defaults above 1."""
    return delegating_fit(train_df, freq, exog_df, lags, alpha, depth, n_jobs)


def save_nothing(model_obj: Any, model_dir: Path) -> None:
    """A save callable that writes nothing."""

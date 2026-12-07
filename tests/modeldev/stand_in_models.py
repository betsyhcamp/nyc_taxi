"""Package-free models on the pipeline contract, for tests of the study harness.

Resolved as the top-level module ``stand_in_models``: tests have no ``__init__.py``,
so pytest imports each test directory's modules by their bare names.
"""

from pathlib import Path
from typing import Any

import pandas as pd


def _hold(levels: pd.DataFrame, horizon: int, freq: str) -> pd.DataFrame:
    """Each series' ``y`` held for the ``horizon`` steps after its ``ds``."""
    return pd.concat(
        pd.DataFrame(
            {
                "unique_id": row.unique_id,
                "ds": pd.date_range(row.ds, periods=horizon + 1, freq=freq)[1:],
                "ypred": row.y,
            }
        )
        for row in levels.itertuples()
    ).reset_index(drop=True)


def _repeat_last(train_df: pd.DataFrame, horizon: int, freq: str) -> pd.DataFrame:
    """Each series' last value, ``horizon`` steps on."""
    return _hold(train_df.sort_values("ds").groupby("unique_id").tail(1), horizon, freq)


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


def mean_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """A strict benchmark holding each series' training mean, unlike the model."""
    levels = (
        train_df.groupby("unique_id")
        .agg(ds=("ds", "max"), y=("y", "mean"))
        .reset_index()
    )
    return _hold(levels, horizon, freq)


def threaded_mean_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    n_jobs: int = 2,
) -> pd.DataFrame:
    """``mean_fit_predict`` with a thread count that defaults above 1."""
    return mean_fit_predict(train_df, horizon, freq, future_x_df)


def recording_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    lags: list[int] | None = None,
    alpha: float = 0.1,
    depth: int = 3,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, None, dict[str, Any]]:
    """A strict fit-and-predict whose model records the exogenous columns and lags
    it received."""
    model = {
        "exog_columns": None if future_x_df is None else list(future_x_df.columns),
        "lags": list(lags or []),
    }
    return _repeat_last(train_df, horizon, freq), None, model


def lag_appending_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    lags: list[int] | None = None,
    alpha: float = 0.1,
    depth: int = 3,
    n_jobs: int = 1,
) -> tuple[pd.DataFrame, None, dict[str, Any]]:
    """``recording_fit_predict``, then an append to ``lags`` in place."""
    result = recording_fit_predict(train_df, horizon, freq, future_x_df, lags)
    assert lags is not None
    lags.append(0)
    return result


def omitting_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    lags: list[int] | None = None,
    alpha: float = 0.1,
    depth: int = 3,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Each series' last value, less every row of the first series."""
    forecast = _repeat_last(train_df, horizon, freq)
    return forecast[forecast["unique_id"] != forecast["unique_id"].iloc[0]]


def save_nothing(model_obj: Any, model_dir: Path) -> None:
    """A save callable that writes nothing."""

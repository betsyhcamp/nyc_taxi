"""Package-free models on the pipeline contract, for tests of the study harness.

Resolved as the top-level module ``stand_in_models``: tests have no ``__init__.py``,
so pytest imports each test directory's modules by their bare names.
"""

import functools
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RECEIVED: list[dict[str, Any]] = []
"""What each ``logging_fit_predict`` call received; a test resets it."""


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


def _mean_levels(train_df: pd.DataFrame) -> pd.DataFrame:
    """Each series' last week as ``ds`` and its training mean as ``y``."""
    return (
        train_df.groupby("unique_id")
        .agg(ds=("ds", "max"), y=("y", "mean"))
        .reset_index()
    )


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
    """Fit through ``delegating_fit``, then forecast each series' last value times
    ``1 + alpha``, so each ``alpha`` scores differently."""
    model = delegating_fit(train_df, freq, exog_df=future_x_df, **hyperparameters)
    forecast = _repeat_last(model["train_df"], horizon, freq)
    return forecast.assign(ypred=forecast["ypred"] * (1 + model["alpha"]))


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


def float_threaded_fit(
    train_df: pd.DataFrame,
    freq: str,
    exog_df: pd.DataFrame | None = None,
    lags: list[int] | None = None,
    alpha: float = 0.1,
    depth: int = 3,
    n_jobs: float = 1.0,
) -> dict[str, Any]:
    """``delegating_fit`` with a thread count that defaults to the float 1.0."""
    return delegating_fit(train_df, freq, exog_df, lags, alpha, depth, int(n_jobs))


def mean_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """A strict benchmark holding each series' training mean, unlike the model."""
    return _hold(_mean_levels(train_df), horizon, freq)


def mean_fit(
    train_df: pd.DataFrame,
    freq: str,
    exog_df: pd.DataFrame | None = None,
    alpha: float = 0.0,
) -> pd.DataFrame:
    """A strict benchmark fit: each series' last week and training mean times
    ``1 + alpha``."""
    levels = _mean_levels(train_df)
    return levels.assign(y=levels["y"] * (1 + alpha))


def delegating_mean_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """Hands ``mean_fit`` exactly what it is given, then holds each level."""
    levels = mean_fit(train_df, freq, exog_df=future_x_df, **hyperparameters)
    return _hold(levels, horizon, freq)


def withholding_mean_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """Logs its last training week in ``RECEIVED``, then calls ``mean_fit`` without
    its settings."""
    RECEIVED.append({"last_ds": train_df["ds"].max()})
    return _hold(mean_fit(train_df, freq, exog_df=future_x_df), horizon, freq)


def workday_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """``mean_fit_predict``, raising unless handed exactly the ``count_workdays``
    feature."""
    columns = None if future_x_df is None else sorted(future_x_df.columns)
    if columns != ["count_workdays", "ds", "unique_id"]:
        raise ValueError(f"handed exogenous columns {columns}")
    return mean_fit_predict(train_df, horizon, freq)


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


def lag_counting_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    lags: list[int] | None = None,
    alpha: float = 0.1,
    depth: int = 3,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Each series' last value times ``len(lags)``, then an append to ``lags`` in
    place."""
    assert lags is not None
    forecast = _repeat_last(train_df, horizon, freq)
    forecast["ypred"] *= len(lags)
    lags.append(0)
    return forecast


def history_bound_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    lags: list[int] | None = None,
    alpha: float = 0.1,
    depth: int = 3,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Each series' last value, or, given no history, an empty forecast."""
    if train_df.empty:
        return pd.DataFrame(
            {
                "unique_id": pd.Series(dtype=object),
                "ds": pd.Series(dtype="datetime64[ns]"),
                "ypred": pd.Series(dtype=float),
            }
        )
    return _repeat_last(train_df, horizon, freq)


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


def model_returning_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """``delegating_fit_predict``, returning in-sample fitted values and
    ``delegating_fit``'s model too."""
    model = delegating_fit(train_df, freq, exog_df=future_x_df, **hyperparameters)
    # A model builds its own frame, so train_df's row labels do not carry over.
    fitted = (
        train_df[["unique_id", "ds"]].assign(ypred=train_df["y"]).reset_index(drop=True)
    )
    return _repeat_last(train_df, horizon, freq), fitted, model


def withholding_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """Calls ``delegating_fit`` without the hyperparameters, so it runs its defaults."""
    delegating_fit(train_df, freq, exog_df=future_x_df)
    return _repeat_last(train_df, horizon, freq)


def hardcoding_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """Calls ``delegating_fit`` with ``n_jobs=True`` hardcoded over the study's."""
    delegating_fit(
        train_df, freq, exog_df=future_x_df, **hyperparameters | {"n_jobs": True}
    )
    return _repeat_last(train_df, horizon, freq)


def fit_skipping_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """A valid forecast that never calls ``delegating_fit``."""
    return _repeat_last(train_df, horizon, freq)


def lag_restoring_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """Hands ``delegating_fit`` an extra lag, then removes it after the call."""
    hyperparameters["lags"].append(0)
    delegating_fit(train_df, freq, exog_df=future_x_df, **hyperparameters)
    hyperparameters["lags"].pop()
    return _repeat_last(train_df, horizon, freq)


def lag_appending_fit(
    train_df: pd.DataFrame,
    freq: str,
    exog_df: pd.DataFrame | None = None,
    lags: list[int] | None = None,
    alpha: float = 0.1,
    depth: int = 3,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """``delegating_fit``, then an append to ``lags`` in place."""
    assert lags is not None
    model = delegating_fit(train_df, freq, exog_df, lags, alpha, depth, n_jobs)
    lags.append(0)
    return model


def faithful_appending_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """Hands ``lag_appending_fit`` exactly what it is given."""
    lag_appending_fit(train_df, freq, exog_df=future_x_df, **hyperparameters)
    return _repeat_last(train_df, horizon, freq)


def numpy_depth_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """Hands ``delegating_fit`` its ``depth`` as a numpy integer."""
    depth = np.int64(hyperparameters["depth"])
    delegating_fit(
        train_df, freq, exog_df=future_x_df, **hyperparameters | {"depth": depth}
    )
    return _repeat_last(train_df, horizon, freq)


def _two_fits(
    train_df: pd.DataFrame,
    freq: str,
    future_x_df: pd.DataFrame | None,
    hyperparameters: dict[str, Any],
    wrong_call: int,
) -> None:
    """Calls ``delegating_fit`` twice, with ``n_jobs=2`` on call ``wrong_call`` only."""
    for call in (0, 1):
        given = hyperparameters | ({"n_jobs": 2} if call == wrong_call else {})
        delegating_fit(train_df, freq, exog_df=future_x_df, **given)


def first_fit_wrong_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """Two fits, the first handed another ``n_jobs``."""
    _two_fits(train_df, freq, future_x_df, hyperparameters, wrong_call=0)
    return _repeat_last(train_df, horizon, freq)


def second_fit_wrong_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """Two fits, the second handed another ``n_jobs``."""
    _two_fits(train_df, freq, future_x_df, hyperparameters, wrong_call=1)
    return _repeat_last(train_df, horizon, freq)


@functools.wraps(delegating_fit)
def namesake_fit(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Named ``delegating_fit`` by ``functools.wraps``, as another module's fit of that
    name would be, while this module's ``delegating_fit`` is another function."""
    return delegating_fit(*args, **kwargs)


def empty_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    **hyperparameters: Any,
) -> pd.DataFrame:
    """A forecast with no rows."""
    return _repeat_last(train_df, horizon, freq).iloc[:0]


def logging_fit_predict(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    lags: list[int] | None = None,
    alpha: float = 0.1,
    depth: int = 3,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Each series' last value, logging the tunables and the last training week in
    ``RECEIVED``."""
    RECEIVED.append({"alpha": alpha, "depth": depth, "last_ds": train_df["ds"].max()})
    return _repeat_last(train_df, horizon, freq)


def save_one_file(model_obj: Any, model_dir: Path) -> None:
    """A save callable writing the model's keys to one file."""
    (model_dir / "model.txt").write_text(repr(sorted(model_obj)))


def save_nothing(model_obj: Any, model_dir: Path) -> None:
    """A save callable that writes nothing."""

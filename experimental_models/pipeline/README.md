# Writing a study callable

A study names its model by dotted path: `model.fit_predict_callable`, and optionally
`model.fit_callable` and `model.save_callable`. This guide says what those callables
must do. The pipeline contract they follow is stated in
`src/fcstnyctaxi/models/__init__.py`; `modeldev` trusts it, and checks only what is
listed under [What `modeldev` checks](#what-modeldev-checks).

## Two shapes

- **A strict fit-and-predict callable,** naming every setting a study sets or tunes,
  with no `**kwargs`:
  `fit_predict(train_df, horizon, freq, future_x_df=None, *, every_setting...)`.
- **A wrapper delegating to a strict fit,** declared as `model.fit_callable`: the
  wrapper takes `**hyperparameters` and passes them to the fit unchanged, calling the fit
  through its own module's global, as `fcstnyctaxi.models.xgboost_weekly` does. The fit
  names every setting and takes no `**kwargs`.

A thread count is named `n_jobs` and defaults to 1, so an unwritten one never runs
every core.

## What a callable receives and returns

- `train_df`: `unique_id`, `ds`, `y`, up to the fold's origin.
- `future_x_df`: when the study names features, one frame keyed `unique_id` / `ds`
  holding only those features; otherwise not passed. Its rows are every panel series
  over every calendar date, or the additional file's rows when the model reads a feature
  from that file; the benchmark never receives the file. tsbricks passes it in place of
  any configured `future_x_df`, so a study never sets it. The development contract's
  `future_x_df`, in `experimental_models/`' top-level modules, is the raw calendar; such
  a callable does not belong in a study.
- It returns `forecast`, `(forecast, fitted)` or `(forecast, fitted, model)`. The
  forecast holds `unique_id`, `ds` and `ypred`: for every series with training rows, one
  finite value for each of the `horizon` weeks after the fold's origin. Anything else is
  refused as a malformed forecast.
- `save_callable(model_obj, model_dir)` writes the returned model into the existing,
  empty `model_dir` and returns `None`.

## The author's responsibilities

- **Forward every setting unchanged, on every call:** no filtering, defaulting, renaming
  or converting. The preflight checks this on one fold only. A wrapper calling its fit
  more than once passes each call its own copy of the settings: a fit editing them in
  place would make the next call differ, and the preflight would refuse it.
- **Confirm the library uses what it is given.** StatsForecast 2.0.1's `AutoETS`,
  `AutoTheta` and `MSTL` ignore exogenous features (`uses_exog=False`), so a study naming
  features runs them silently unchanged.
- **Name the module that defines the callable.** The study folder's code record copies
  the modules the study's paths name, so a path to a re-export leaves the definition out.

## What `modeldev` checks

At load:

- **A strict endpoint:** the declared fit, else the fit-and-predict callable, takes no
  `**kwargs`.
- **The thread default:** an unwritten `n_jobs` must default to 1.
- **The binding,** for both blocks: a wrapper's module must bind the declared fit's name
  to the declared fit itself, so the endpoint checked is the function the wrapper's
  module would call. Whether the wrapper calls it is the preflight's check, for the
  model only.
- **`future_x_df` is refused as a setting,** in either block's features, fixed
  hyperparameters or search space.

At the study's start, the **preflight** runs the model on validation's earliest origin,
each searched parameter at its lower bound. With a declared fit, the wrapper's module
must still bind it, so a fit module reloaded since load is refused; every call of the
fit on that fold must receive exactly the study's settings, compared on entry; and a fit
never called is refused. A benchmark's declared fit is not observed. A declared save
callable must write the model.

## Examples

Both runnable examples forecast from each series' last training week, so they assume
every series with training rows has a row at the fold's origin.

A strict StatsForecast AutoARIMA with exogenous features, run through the preflight on
synthetic data:

```python
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA


def auto_arima_exog_weekly(
    train_df: pd.DataFrame,
    horizon: int,
    freq: str,
    future_x_df: pd.DataFrame | None = None,
    season_length: int = 52,
    max_p: int = 5,
    max_q: int = 5,
    n_jobs: int = 1,
) -> pd.DataFrame:
    model = AutoARIMA(season_length=season_length, max_p=max_p, max_q=max_q)
    sf = StatsForecast(models=[model], freq=freq, n_jobs=n_jobs)
    if future_x_df is None:
        forecast = sf.forecast(df=train_df, h=horizon)
    else:
        # Training rows take their features from the frame; each series' next
        # `horizon` weeks are its future regressors.
        history = train_df.merge(future_x_df, on=["unique_id", "ds"], how="left")
        last = train_df.groupby("unique_id")["ds"].max().rename("last_ds")
        future = future_x_df.merge(last, on="unique_id")
        future = (
            future[future["ds"] > future["last_ds"]]
            .sort_values(["unique_id", "ds"])
            .groupby("unique_id")
            .head(horizon)
            .drop(columns="last_ds")
        )
        forecast = sf.forecast(df=history, h=horizon, X_df=future)
    if "unique_id" not in forecast:
        forecast = forecast.reset_index()
    return forecast.rename(columns={"AutoARIMA": "ypred"})[["unique_id", "ds", "ypred"]]
```

A delegating GBT pair over the shipped XGBoost fit, also run through the preflight; the
study declares `fit_callable: fcstnyctaxi.models.xgboost_weekly.xgboost_weekly_fit` and
may declare `xgboost_weekly_save`:

```python
from fcstnyctaxi.models.xgboost_weekly import xgboost_weekly_fit, xgboost_weekly_predict


def xgboost_l1_weekly(train_df, horizon, freq, future_x_df=None, **hyperparameters):
    model = xgboost_weekly_fit(train_df, freq, exog_df=future_x_df, **hyperparameters)
    forecast = xgboost_weekly_predict(
        mlfcst=model, horizon=horizon, future_x_df=future_x_df
    )
    return forecast, None, model
```

A Chronos-2 sketch, **unrun**: Chronos and torch are not installed here, so the
library calls below are unchecked. A zero-shot model has no fit, so it is a strict
fit-and-predict callable:

```python
def chronos2_weekly(
    train_df, horizon, freq, future_x_df=None, model_id="amazon/chronos-2",
    context_length=512,
):
    pipeline = Chronos2Pipeline.from_pretrained(model_id)  # unchecked
    context = train_df.groupby("unique_id").tail(context_length)
    forecast = pipeline.predict_df(  # unchecked: names and quantile column
        context, prediction_length=horizon, id_column="unique_id",
        timestamp_column="ds", target="y",
    )
    return forecast.rename(columns={"0.5": "ypred"})[["unique_id", "ds", "ypred"]]
```

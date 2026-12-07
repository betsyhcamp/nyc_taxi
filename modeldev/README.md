# modeldev

The model development harness. A study tunes one model's hyperparameters on
validation months and scores the choice once on test months. Everything that defines
it lives in one study config file, which is checked completely before the first fit,
then resolved and hashed so a resumed study provably runs what it started with.

`study_config.py` holds the file's schema and loader; `resolved_study.py` its resolved
form and hash; `evaluation.py` prepares a study and evaluates one configuration;
`preflight.py` checks the model first. Reading inputs, writing records and searching
are not built yet.

## Where things live

| what                    | where                                                       |
| ----------------------- | ----------------------------------------------------------- |
| study config files      | `modeldev/studies/<name>.yaml`; copy `xgboost_example.yaml` |
| models not yet deployed | `experimental_models/pipeline/`, on the pipeline contract   |
| tests                   | `tests/modeldev/`                                           |

`modeldev/` and `experimental_models/` sit at the repo root, outside the Train image:
the wheel packages only `src/fcstnyctaxi`, and `docker/Dockerfile.train` copies only
`src/`, `config/` and the lock files. A model under development cannot be named in
Train's config instead, because the image probe imports every module that config
names. Neither package is installed, so both resolve only from the repo root, as
[`experimental_models/README.md`](../experimental_models/README.md) explains.

## The study config file

`load_study_config(path)` loads one and runs every check decidable from the file and
the code it names. Like Train's loader, it refuses a repeated key, which YAML would
silently resolve to its last value. Each field, as `studies/xgboost_example.yaml`
writes it:

| field                                       | holds                                                                                                                                                                                                   |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `inputs`                                    | `panel`, `calendar` and optional `additional_exog`, each `gs://<bucket>/<path>` or a local path                                                                                                         |
| `model.name`                                | a label for records, matching `[a-z0-9_]+`                                                                                                                                                              |
| `model.fit_predict_callable`                | what a backtest fold runs                                                                                                                                                                               |
| `model.fit_callable`, `model.save_callable` | optional and independent; declare the fit when the fit-and-predict callable delegates to one                                                                                                            |
| `model.features`                            | `exog_features`, columns the inputs carry, and the feature-engineering arguments such as `lags`                                                                                                         |
| `model.fixed_hyperparameters`               | the other fixed values, `freq` and `n_jobs` among them                                                                                                                                                  |
| `benchmark`                                 | the model every comparison is against: a block like `model`'s, with no `save_callable`                                                                                                                  |
| `search_space`                              | per tuned name, `{type: float or int, low, high, log}`                                                                                                                                                  |
| `validation_periods`, `test_periods`        | Train's `EvaluationPeriods`, each listing or deriving its start months: validation months choose hyperparameters; optional test months score the choice once                                            |
| `objective`                                 | a `metric` falling as error falls, `wape` by default, and required `horizon_weights`, normalized; each origin counts once per horizon                                                                   |
| `reference_metrics`                         | scored beside the objective, never its metric; `[wrmae_pooled, signed_bias_pooled]` by default                                                                                                          |
| `sampler`                                   | `tpe`, `random` or `grid`, with a required `seed` from 0 to `2**32 - 1`. TPE's `constant_liar`, `multivariate` and `n_startup_trials` are required, since their defaults differ between Optuna versions |
| `pruner`                                    | `wilcoxon` (the default), `median` or `none`                                                                                                                                                            |
| `n_trials`                                  | 100 by default                                                                                                                                                                                          |
| `fold_artifacts`                            | which folds keep fitted values and models: `none`, `last`, `last_per_month` (the default), `all`, or a list of dates                                                                                    |

## Rules

**Callables follow the pipeline contract** in `src/fcstnyctaxi/models/__init__.py` and
live under `fcstnyctaxi.models` (Train's models) or `experimental_models.pipeline`
(models not yet deployed). Location is the only signal a check can read, so a callable
elsewhere is refused before its module is imported.

**Each name in one place.** A name in two of `features`, `fixed_hyperparameters` and
`search_space` is refused, and in both of the benchmark's `features` and
`fixed_hyperparameters`. Hyperparameters end in the fit callable when one is
declared, otherwise in the fit-and-predict callable. That endpoint must declare no
`**kwargs` and must name every hyperparameter, so a misspelling fails at load. With a
declared fit, the fit-and-predict callable must take every hyperparameter too, by name
or through `**kwargs`. Every required parameter of either must be supplied.

**`n_jobs` is fixed at 1.** It is never searched, and wherever the endpoint takes it,
the value the study sets in `features` or `fixed_hyperparameters`, or else the default,
must be the integer 1. `OMP_NUM_THREADS=1` caps XGBoost but not LightGBM, and one
thread keeps a run reproducible.

**The benchmark is a model in another role.** Its callables are checked as the
model's are, `n_jobs` included, from its own `features` and `fixed_hyperparameters`,
since it has no search space. It declares no `save_callable`, since a benchmark's
models are never saved. Its `name` differs from `model.name`, since one name in both
roles would label two forecasts as one; compare a model with itself under two names.
With a declared `fit_callable`, its validation backtest is recorded as the preflight
records the model's fit: the fit must be called, and every call must receive exactly
the benchmark's settings. Which folds called it is not checked.

**`freq` is a fixed hyperparameter** because tsbricks hands a callable only its
hyperparameters, `predict_params` and `future_x_df`. `freq` and `lags`, like `n_jobs`,
are refused from the search space, since a range yields only a number.
`rolling_mean_window` can be searched; the example holds it fixed by choice.

**Each window lists or derives its start months.** A listed `start_months` must be
strictly increasing, and `n_start_months` and `start_month_step` are then ignored, as
in Train. `null` derives them as Train does, from those two fields: test's latest
period ends on the panel's last complete month, and validation's on the month before
test's first start month, so the windows meet without sharing an origin. With no test
window, validation's ends on the last complete month. The windows share
`forecast_horizon_months`. When both list their months, test must start after
validation's last start month.

**Features are columns the inputs carry.** `exog_features` may name any column of the
calendar or the additional file, each once, so adding a feature is adding a column and
naming it. It never names `unique_id`, `ds` or `y`, since the exogenous frame is joined
onto the panel. Which input holds a name is checked once the inputs are read. Train
keeps its fixed menu; a chosen feature joins Feature's contract when its model moves to
`src/fcstnyctaxi/models/`.

**The objective falls as error falls.** `objective.metric` is `wape`, `wrmae_pooled` or
`wrmae_per_series`, since a search keeps the lowest value and a signed bias metric is
lowest for the most negative bias. Signed metrics remain valid `reference_metrics`. The
horizon weights must sum to a finite total.

**YAML's float trap.** PyYAML reads `1e-8` as text, since a float needs a dot and a
signed exponent: write `1.0e-8`. Numbers and booleans load strictly, and any text that
parses as a number is refused with its fix, a quoted number included. In
`fixed_hyperparameters` it would otherwise reach the model as text, and XGBoost fits
`learning_rate='0.5'` without complaint. So text that looks like a number cannot be
written anywhere, names and paths included.

## The resolved study and its hash

`resolve_study(config, config_dir)` builds what a study runs: the validated file with
its defaults, the normalized horizon weights and averaging rule, and the Train settings
it reads, which are `base/data.yaml`'s `data` block, `train/backtest.yaml`, and the
tiering and weighting in `train/modeling.yaml`. The hash, `sha256:<hex>` of that
content as key-sorted JSON, ignores comments, number spelling and key order. It leaves
out `n_trials`, so a study can be extended, and code and library versions, which each
trial will record. When a resume is refused, `differing_keys` names what changed.

Values in `features` and `fixed_hyperparameters` are limited to text, numbers,
booleans, null, lists and mappings with text keys, so the hash tells every value
apart; infinities and NaN are recorded as `Infinity` and `NaN`.

A schema change that adds a defaulted field changes every hash, so a study in progress
refuses to resume after that upgrade: finish it first, or start a new study.

## Preparing a study and evaluating a configuration

`prepare_study(config, resolved, panel, calendar, additional_exog)` fixes everything a
study holds constant, in a frozen `PreparedStudy`. It takes Train's settings from
`resolved` alone, so what runs is what was hashed, and refuses a resolved study of
another config. In order, it:

1. refuses a named feature that is a column of no input or of both, listing each
   input's columns;
1. trims the panel to `unique_id`, `ds` and `y`, the calendar to its five structural
   columns and the named calendar features, and the additional file to its keys and
   the named file features, dropping the file when no named feature comes from it;
1. resolves each window's start months and origins, test first, and refuses a
   validation window that does not end before test begins;
1. refuses a panel starting after validation's earliest origin, whose fold would have
   nothing to train on;
1. refuses a key in Train's layers that the backtest config would silently drop;
1. resolves `fold_artifacts` in each window;
1. runs the preflight;
1. backtests the benchmark once on each window, validation first, since its results
   depend on nothing a trial changes.

**The preflight** runs the model on the whole panel at validation's earliest origin,
each searched parameter at its `low`, so a model that cannot run fails before the
benchmark is fitted. With a declared fit, it records what the fit receives at each
call and refuses a wrapper that never calls it, or hands it other hyperparameters than
the study resolved, compared as JSON so `True` and `1.0` differ from `1`. The wrapper
must call the fit through its module global. With a declared save callable, it saves
the fold's model into an empty temporary directory, whatever `fold_artifacts` says,
and refuses a save that writes nothing.

`evaluate_configuration(prepared, sampled=..., window=..., origins=..., purpose=...)`
backtests the model with `sampled`, which names exactly the search space's parameters,
and scores it. The caller fixes `purpose`; no study sets it:

| `purpose` | scores                                | against the benchmark          | keeps fold artifacts                    |
| --------- | ------------------------------------- | ------------------------------ | --------------------------------------- |
| `trial`   | the objective                         | when the objective is relative | none                                    |
| `record`  | the objective and `reference_metrics` | always                         | the window's `fold_artifacts` selection |

A record call covers its whole window; a trial may name a subset of the window's
origins. A trial on the test window is refused: test scores a chosen configuration once,
through a record call. The objective sums each weighted horizon's mean over origins,
from evaluate's summary rows, times its normalized weight; a call whose origins never
reach a weighted horizon, or whose value there is not finite, is refused. `per_origin`
holds one row per origin and horizon, its `weeks_actualized` and `weeks_in_month`
describing that row's target month.

**Every fold's forecast is checked.** Each series with training rows owes exactly one
finite forecast for each week of the horizon after the origin, from the model and the
benchmark alike, since the monthly rollup would score a missing or non-finite week as
zero. Missing, extra, repeated or non-finite weeks raise `MalformedForecastError`,
naming the block and the origin, as do a forecast lacking `unique_id`, `ds` or
`ypred` and a `ypred` holding anything but numbers, booleans included. A model that
cannot forecast some series carries its own fallback in its wrapper. A series whose
actuals stop before an origin fails too: MLForecast and StatsForecast forecast it from
its own last week, which the check refuses.

**One adapter.** Every `fcstnyctaxi` name `modeldev` uses comes through `_train.py`,
and a test refuses any other `modeldev` module importing `fcstnyctaxi`, so a move to
its own package starts from one file.

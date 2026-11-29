# modeldev

The model development harness. A study tunes one model's hyperparameters on
validation months and scores the choice once on test months. Everything that defines
it lives in one study config file, which is checked completely before the first fit,
then resolved and hashed so a resumed study provably runs what it started with.

`study_config.py` holds the file's schema and loader; `resolved_study.py` its resolved
form and hash. Running a study is not built yet.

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
| `model.features`                            | `exog_features`, valid by Train's rule, and the feature-engineering arguments such as `lags`                                                                                                            |
| `model.fixed_hyperparameters`               | the other fixed values, `freq` and `n_jobs` among them                                                                                                                                                  |
| `search_space`                              | per tuned name, `{type: float or int, low, high, log}`                                                                                                                                                  |
| `validation_periods`, `test_periods`        | Train's `EvaluationPeriods`: validation months choose hyperparameters; optional test months score the choice once                                                                                       |
| `objective`                                 | a registry `metric`, `wape` by default, and required `horizon_weights`, normalized; each origin counts once per horizon                                                                                 |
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
`search_space` is refused. Hyperparameters end in the fit callable when one is
declared, otherwise in the fit-and-predict callable. That endpoint must declare no
`**kwargs` and must name every hyperparameter, so a misspelling fails at load. With a
declared fit, the fit-and-predict callable must take every hyperparameter too, by name
or through `**kwargs`. Every required parameter of either must be supplied.

**`n_jobs` is fixed at 1.** It is never searched, and wherever the endpoint takes it,
the value the study sets in `features` or `fixed_hyperparameters`, or else the default,
must be the integer 1. `OMP_NUM_THREADS=1` caps XGBoost but not LightGBM, and one
thread keeps a run reproducible.

**`freq` is a fixed hyperparameter** because tsbricks hands a callable only its
hyperparameters, `predict_params` and `future_x_df`. `freq` and `lags`, like `n_jobs`,
are refused from the search space, since a range yields only a number.
`rolling_mean_window` can be searched; the example holds it fixed by choice.

**Months are always listed.** `EvaluationPeriods` says `null` means derive the months
from the panel; studies must list `start_months` in both windows instead. The windows
share `forecast_horizon_months`, and test starts after the last validation start
month. `n_start_months` and `start_month_step` are required and ignored, as in Train.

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

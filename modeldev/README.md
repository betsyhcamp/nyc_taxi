# modeldev

The model development harness. A study tunes one model's hyperparameters on
validation months and scores the choice once on test months. It is defined by two
files, merged and checked completely before the first fit, then resolved and hashed so
a resumed study provably runs what it started with.

`study_config.py` holds the schema and loader; `resolved_study.py` the resolved form
and hash; `evaluation.py` prepares a study and evaluates one configuration;
`preflight.py` checks the model first; `study_directory.py` and `records.py` write what
a study did; `run_fixed.py` scores one fixed configuration. Searching is not built yet.

## Where things live

| what                    | where                                                                                    |
| ----------------------- | ---------------------------------------------------------------------------------------- |
| study files             | `notebooks/studies/<group>/`: one `group_protocol.yaml` and the study files naming it    |
| study folders           | `local_outputs/dev/modeldev/<study_id>/`, then the same path under the protocol's bucket |
| models not yet deployed | `experimental_models/pipeline/`, on the pipeline contract                                |
| tests                   | `tests/modeldev/`                                                                        |

`modeldev/` and `experimental_models/` sit at the repo root, outside the Train image:
the wheel packages only `src/fcstnyctaxi`, and `docker/Dockerfile.train` copies only
`src/`, `config/` and the lock files. A model under development cannot be named in
Train's config instead, because the image probe imports every module that config
names. Neither package is installed, so both resolve only from the repo root, as
[`experimental_models/README.md`](../experimental_models/README.md) explains.

## The group protocol and the study file

A **group protocol** is an evaluation protocol, what OpenML calls a task: the data,
windows, objective, benchmark and Train's scoring settings that decide what a score
means. Studies naming one group protocol, run on the same data, form a **comparable
group**, whose scores can be ranked against each other. A **study file** names its
group protocol and holds the candidate. A key belongs in the group protocol when two
studies differing in it would score differently; the example group,
[`example/group_protocol.yaml`](../notebooks/studies/example/group_protocol.yaml) and
[`example/xgboost_tuning.yaml`](../notebooks/studies/example/xgboost_tuning.yaml),
shows the split.

`load_study_config(path)` loads the study file and the group protocol it names, refuses
a key written in the wrong file or in neither, and runs every check decidable from the
files and the code they name. Like Train's loader, it refuses a repeated key, which YAML
would silently resolve to its last value. A relative path resolves from the folder of
the file naming it, so the command, a notebook and any working folder read the same
data.

The group protocol:

| field                                                                           | holds                                                                                                                                                                 |
| ------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `inputs.panel`, `inputs.calendar`                                               | each `gs://<bucket>/<path>` or a local path                                                                                                                           |
| `data`, `tiering`, `weighting`, `cross_validation`, `evaluation`, `aggregation` | Train's blocks, copied from `base/data.yaml`, `train/modeling.yaml` and `train/backtest.yaml`; `evaluation`'s metrics score no study, but tsbricks requires the block |
| `validation_periods`, `test_periods`                                            | Train's `EvaluationPeriods`, each listing or deriving its start months: validation months choose hyperparameters; optional test months score the choice once          |
| `objective`                                                                     | a `metric` falling as error falls, `wape` by default, and required `horizon_weights`, normalized; each origin counts once per horizon                                 |
| `reference_metrics`                                                             | scored beside the objective, never its metric; `[wrmae_pooled, signed_bias_pooled]` by default                                                                        |
| `benchmark`                                                                     | the model every comparison is against: a block like the study file's `model`, with no `save_callable`; a benchmark names no features                                  |
| `storage`                                                                       | `bucket_name`, read only by `task sync-study`                                                                                                                         |

The study file:

| field                                       | holds                                                                                                                                                                                                                     |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `group_protocol`                            | the group protocol's path, a local file                                                                                                                                                                                   |
| `inputs.additional_exog`                    | optional; `gs://<bucket>/<path>` or a local path                                                                                                                                                                          |
| `model.name`                                | a label for records, matching `[a-z0-9_]+`                                                                                                                                                                                |
| `model.fit_predict_callable`                | what a backtest fold runs                                                                                                                                                                                                 |
| `model.fit_callable`, `model.save_callable` | optional and independent; declare the fit when the fit-and-predict callable delegates to one                                                                                                                              |
| `model.features`                            | `exog_features`, columns the inputs carry, and the feature-engineering arguments such as `lags`                                                                                                                           |
| `model.fixed_hyperparameters`               | the other fixed values, `freq` among them                                                                                                                                                                                 |
| `search`                                    | optional: `space`, per tuned name `{type: float or int, low, high, log}`; `sampler`, `tpe`, `random` or `grid` with a required `seed`; `pruner`, `wilcoxon` (the default), `median` or `none`; `n_trials`, 100 by default |
| `fold_artifacts`                            | which folds keep fitted values and models: `none`, `last`, `last_per_month` (the default), `all`, or a list of dates                                                                                                      |

TPE's `constant_liar`, `multivariate` and `n_startup_trials` are required, since their
defaults differ between Optuna versions; a seed runs from 0 to `2**32 - 1`.

**The incumbent** is a study file with no `search` block and Train's values copied into
its model block, as
[`example/xgboost_incumbent.yaml`](../notebooks/studies/example/xgboost_incumbent.yaml)
is. It is a snapshot: nothing reads Train's config for it.

## Rules

**Callables follow the pipeline contract** in `src/fcstnyctaxi/models/__init__.py` and
live under `fcstnyctaxi.models` (Train's models) or `experimental_models.pipeline`
(models not yet deployed). Location is the only signal a check can read, so a callable
elsewhere is refused before its module is imported.

**Each name in one place.** A name in two of `features`, `fixed_hyperparameters` and
`search.space` is refused, and in both of the benchmark's `features` and
`fixed_hyperparameters`. Hyperparameters end in the fit callable when one is
declared, otherwise in the fit-and-predict callable. That endpoint must declare no
`**kwargs` and must name every hyperparameter, so a misspelling fails at load. With a
declared fit, the fit-and-predict callable must take every hyperparameter too, by name
or through `**kwargs`. Every required parameter of either must be supplied.

**`n_jobs` is written, or defaults to 1.** It is never searched. A value written in
`features` or `fixed_hyperparameters` passes as written, since the files record it;
where neither writes it, the endpoint's default must equal 1, so a model that
silently runs every thread is refused. Wherever a study file sets `n_jobs`, a comment
reads `# for reproducibility set n_jobs=1 for LightGBM; for other models, determine allowed n_jobs in model library docs`. Run studies side by side only when every
`n_jobs` is 1, and expect one process loading XGBoost and LightGBM with `n_jobs` above
1 not to speed LightGBM up. Nothing sets a thread variable: `OMP_NUM_THREADS=1` caps
XGBoost whatever its `n_jobs`.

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
are refused from `search.space`, since a range yields only a number.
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

`resolve_study(config)` builds what a study runs, reading no file: the merged files with
their defaults, and the normalized horizon weights and averaging rule. The hash,
`sha256:<hex>` of that content as key-sorted JSON, ignores comments, number spelling
and key order. It leaves out `search.n_trials`, so a study can be extended, and code
and library versions, which the study folder records. It holds absolute input paths, so
moving a checkout changes it. When a resume is refused, `differing_keys` names what
changed.

Values in `features` and `fixed_hyperparameters` are limited to text, numbers,
booleans, null, lists and mappings with text keys, so the hash tells every value
apart; infinities and NaN are recorded as `Infinity` and `NaN`.

A schema change that adds a defaulted field changes every hash, so a study in progress
refuses to resume after that upgrade: finish it first, or start a new study.

## Preparing a study and evaluating a configuration

`prepare_study(config, resolved, panel, calendar, additional_exog)` fixes everything a
study holds constant, in a frozen `PreparedStudy`. It takes Train's blocks from the
config and refuses a resolved study of another config, so what runs is what was
hashed. In order, it:

1. refuses a named feature that is a column of no input or of both, listing each
   input's columns;
1. trims the panel to `unique_id`, `ds` and `y`, the calendar to its five structural
   columns and the named calendar features, and the additional file to its keys and
   the named file features, dropping the file when no named feature comes from it;
1. resolves each window's start months and origins, test first, and refuses a
   validation window that does not end before test begins;
1. refuses a panel starting after validation's earliest origin, whose fold would have
   nothing to train on;
1. refuses a key in the backtest blocks that the backtest config would silently drop;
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
backtests the model with `sampled`, a value for each searched parameter or `{}` with no
`search` block, and scores it. The caller fixes `purpose`; no study sets it:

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

## Running a fixed configuration

From the repo root, `uv run python -m modeldev fixed <study file>` runs `run_fixed`. It
refuses a study file with a `search` block, scores the one configuration on validation
and then on test, writes the study folder, and prints the folder and the command that
uploads it. Every command runs through `uv run`, which installs what the lock requires;
it syncs inexactly, so a package installed outside the lock stays in the environment
and is not recorded.

`run_fixed` scores the test window on every run, so choosing among fixed runs by their
`sealed_test` scores tunes on the test window.

## The study folder

```
local_outputs/dev/modeldev/<study_id>/
  study.log
  config/       study.yaml and group_protocol.yaml as written; resolved_study.json
  code/         git_hash.txt; diff.patch when the tree is dirty; each declared callable's
                module; pyproject.toml, uv.lock and .python-version
  inputs/       sources.json, each input's location and byte hash; the inputs as trimmed
  validation/   the validation record
  sealed_test/  the test record, when the study has a test window
```

The module copies record an uncommitted model, which `diff.patch` leaves out with every
untracked file. A record is one configuration's scores on one whole window: Train's
backtest and evaluate files under Train's names, the composed config the backtest ran,
a copy of the calendar, the benchmark's monthly series, fold artifacts, and
`manifest.json`, written last. A fold folder holds what the callable returned, so a
missing `fitted_values.parquet` means none were returned and no `model/` means no save
callable. A study is complete when every window's record has its manifest.

**The comparable-group key.** Each manifest's `comparable_group` holds two hashes.
`protocol` covers the group protocol's settings less its inputs and bucket; `data`
covers each window's start months, the horizon, `y`'s dtype, and the panel's and
calendar's rows up to the last scored week. A later Feature run leaves a group whole
only if the windows and those rows are unchanged; derived start months move when a
month completes.
To find why two records differ: for the protocol, `differing_keys` on the two
`config/resolved_study.json` contents; for the data, each manifest's start months, then
`inputs/sources.json`, then the two snapshots up to the last scored week.

The comparable-group key covers the protocol and the data, not code: when two records'
`code/git_hash.txt` differ or either ends in `-dirty`, compare their `code/` before their
scores.

**Uploading.** `task sync-study STUDY=<study folder>` copies the folder to the same path
under the group protocol's bucket, every record manifest last, so a manifest in the
bucket means its record arrived. It deletes nothing there. Delete a local study only
after the task returns.

**Replaying a study.**

1. Copy the study's `config/` into a new group folder.
1. Set the copied study file's `group_protocol` to the copied `group_protocol.yaml`.
1. Point the protocol's `inputs.panel` and `inputs.calendar` at the study's
   `inputs/time_series_snapshot.parquet` and `inputs/fiscal_calendar.parquet`.
1. Point the study file's `inputs.additional_exog` at `inputs/additional_exog.parquet`,
   or delete it when the study has no such snapshot.
1. Check out the commit in `code/git_hash.txt`, less any `-dirty` suffix, then apply
   `code/diff.patch` when present, restoring any copied module that was untracked.

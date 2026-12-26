# `modeldev`: A model development harness

A study tunes one model's hyperparameters on
validation months and scores the choice once on test months. A study is defined by two
files, merged and checked before the first fit.

`study_config.py` holds the schema, the loader and the resolved form; `evaluation.py`
prepares a study, preflights its model and evaluates one configuration;
`study_directory.py` and `records.py` write what a study did; `run_fixed.py` scores one
fixed configuration. Searching is not built yet.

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

A **group protocol** is an evaluation protocol common across a group of studies and the protocol includes the data,
windows, objective, benchmark and Train's scoring settings that decide what a score
means. Studies naming one group protocol, run on the same data, form a **comparable
group**, whose scores can be ranked apples-to-apples. A **study file** names its
group protocol and holds the candidate settings. As an illustration, the example group,
[`example/group_protocol.yaml`](../notebooks/studies/example/group_protocol.yaml) and
[`example/xgboost_tuning.yaml`](../notebooks/studies/example/xgboost_tuning.yaml),
shows the split.

`load_study_config(path)` loads the study file and the group protocol it names, refuses
a key written in the wrong file or in neither, validates the merged files strictly, and
checks each block's callables as [Rules](#rules) lists. Like Train's loader, it refuses
a repeated key, which YAML would silently resolve to its last value. A plain path
resolves from the folder of the file naming it, so the command, a notebook and any
working folder read the same data; a URI of any scheme `fsspec` reads is used as
written.

The group protocol:

| field                                                                           | holds                                                                                                                                                                        |
| ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `inputs.panel`, `inputs.calendar`                                               | each a URI `fsspec` reads, used as written, or a plain path                                                                                                                  |
| `data`, `tiering`, `weighting`, `cross_validation`, `evaluation`, `aggregation` | Train's blocks, copied from `base/data.yaml`, `train/modeling.yaml` and `train/backtest.yaml`; `evaluation`'s metrics score no study, but tsbricks requires the block        |
| `validation_periods`, `test_periods`                                            | Train's `EvaluationPeriods`, each listing or deriving its start months: validation months choose hyperparameters; optional test months score the choice once                 |
| `objective`                                                                     | a `metric` falling as error falls, `wape` by default, and required `horizon_weights`, normalized; each origin counts once per horizon                                        |
| `reference_metrics`                                                             | scored beside the objective, which a record scores once if listed here too; `[wrmae_pooled, signed_bias_pooled]` by default                                                  |
| `benchmark`                                                                     | the model every comparison is against: a block like the study file's `model`; its models are never saved, and its features are calendar columns, never the additional file's |
| `storage`                                                                       | `bucket_name`, read only by `task sync-study`                                                                                                                                |

The study file:

| field                                       | holds                                                                                                                                                                                                                     |
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `group_protocol`                            | the group protocol's path, a local file                                                                                                                                                                                   |
| `inputs.additional_exog`                    | optional; a URI `fsspec` reads, used as written, or a plain path                                                                                                                                                          |
| `model.name`                                | a label for records, matching `[a-z0-9_]+`                                                                                                                                                                                |
| `model.fit_predict_callable`                | what a backtest fold runs                                                                                                                                                                                                 |
| `model.fit_callable`, `model.save_callable` | optional and independent; declare the fit when the fit-and-predict callable delegates to one                                                                                                                              |
| `model.features`                            | `exog_features`, columns the inputs carry, and the feature-engineering arguments such as `lags`                                                                                                                           |
| `model.fixed_hyperparameters`               | the other fixed values, `freq` among them                                                                                                                                                                                 |
| `search`                                    | optional: `space`, per tuned name `{type: float or int, low, high, log}`; `sampler`, `tpe`, `random` or `grid` with a required `seed`; `pruner`, `wilcoxon` (the default), `median` or `none`; `n_trials`, 100 by default |
| `fold_artifacts`                            | required: which folds keep fitted values and models, `none`, `all`, or a list of origin dates, each named once                                                                                                            |

TPE's `constant_liar`, `multivariate` and `n_startup_trials` are required, since their
defaults differ between Optuna versions; a seed runs from 0 to `2**32 - 1`.

**The incumbent** is a study file with no `search` block and Train's values copied into
its model block, as
[`example/xgboost_incumbent.yaml`](../notebooks/studies/example/xgboost_incumbent.yaml)
is. It is a snapshot: nothing reads Train's config for it.

## Rules

**Callables follow the pipeline contract** in `src/fcstnyctaxi/models/__init__.py`;
[`experimental_models/pipeline/README.md`](../experimental_models/pipeline/README.md) is
the guide to writing one. `modeldev` trusts the contract and checks only this:

- **A strict endpoint.** Each block's endpoint, its declared fit or else its
  fit-and-predict callable, takes no `**kwargs`, so a misspelled setting fails.
- **The binding,** for both blocks. A wrapper's module binds the declared fit's name to
  the declared fit, so the endpoint checked is the function the wrapper's module would
  call.
- **The forwarding check,** for the model only. The preflight's one fold refuses a
  binding changed since load, and a declared fit never called or called with other
  settings than the study's. A benchmark's declared fit is not observed.
- **`future_x_df` is never a setting.** tsbricks passes the exogenous frame under that
  name, replacing any written value, so a study naming it is refused.

**Each name in one place:** `features`, `fixed_hyperparameters` or `search.space`.

**`n_jobs` is written, or defaults to 1.** It is never searched, and an unwritten one
whose default isn't 1 is refused, since that model would silently run every thread.
Wherever a study file sets `n_jobs`, a comment reads `# for reproducibility set n_jobs=1 for LightGBM; for other models, determine allowed n_jobs in model library docs`.
Run studies side by side only when every `n_jobs` is 1; above 1, one process loading
XGBoost and LightGBM may not speed LightGBM up. Nothing sets `OMP_NUM_THREADS=1`, which
caps XGBoost whatever its `n_jobs`.

**The benchmark is a model in another role.** Its models are never saved, so a
`save_callable` there is ignored; its `name` must differ from `model.name`, and it may
name calendar features but no column of the additional file, which each study sets for
itself. It never receives that file, which would otherwise set its exogenous frame's
rows.

**`freq` is a hyperparameter**, since a callable receives it no other way; Train's
composition check refuses one other than `data.freq`. `lags` and `n_jobs` cannot be
searched.

**Each window lists or derives its start months.** A listed `start_months` overrides
`n_start_months` and `start_month_step`; `null` derives them as Train does: test ends on
the panel's last complete month, and validation on the month before test's first start
month, or on the last complete month with no test window.

**Features are columns the inputs carry:** `exog_features` names any calendar or
additional-file column but `unique_id`, `ds` and `y`. A new feature joins Feature's
contract when its model moves to `src/fcstnyctaxi/models/`.

**The objective falls as error falls:** `objective.metric` is `wape`, `wrmae_pooled` or
`wrmae_per_series`, since a search keeps the lowest value; signed metrics go in
`reference_metrics`.

**YAML's float trap:** PyYAML reads `1e-8` as text; write `1.0e-8`. Text that parses as
a number is refused anywhere, names and paths included, since XGBoost would fit
`learning_rate='0.5'` without complaint.

## The resolved study

`resolve_study(config)` builds what a study runs, reading no file: the merged files with
their defaults, and the normalized horizon weights and averaging rule. It leaves out
`search.n_trials`, so a study is extended by raising it. Infinities and NaN are kept as
`Infinity` and `NaN`, apart from null. It holds absolute input paths, and values as JSON
writes them: integer keys and dates as text, and a set in iteration order;
`config/study.yaml` and `config/group_protocol.yaml` keep the originals. The study folder
stores it as `config/resolved_study.json`, keys sorted.

## Preparing a study and evaluating a configuration

`prepare_study(config, panel, calendar, additional_exog)` fixes everything a study
holds constant, in a frozen `PreparedStudy`, from its own copy of the config. In order,
it:

1. resolves the config for its normalized horizon weights;
1. refuses a named feature that is a column of no input or of both, listing each
   input's columns, and a benchmark feature that is a column of the additional file;
1. trims the panel to `unique_id`, `ds` and `y`, the calendar to its five structural
   columns and the named calendar features, and the additional file to its keys and
   the named file features, dropping the file when no named feature comes from it;
1. resolves each window's start months and origins, test first, and refuses a
   validation window that does not end before test begins;
1. refuses a panel starting after validation's earliest origin, whose fold would have
   nothing to train on;
1. refuses a key in the backtest blocks that the backtest config would silently drop;
1. resolves `fold_artifacts` in each window, refusing a date that is no origin;
1. runs the preflight;
1. backtests the benchmark once on each window, validation then test, since its results
   depend on nothing a trial changes; the order keeps a benchmark sharing state across
   calls scoring as before.

**The preflight** runs the model's first real fold, on the whole panel at validation's
earliest origin, each searched parameter at its `low`. With a declared fit, the
wrapper's module must still bind it, so a fit module reloaded since load is refused,
and every call of the fit is compared with the study's settings on entry; a fit never
called, or called with other settings, is refused. A declared save callable must write
the model, whatever the study keeps. All of this fails before the benchmark is fitted.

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
  code/         git_hash.txt; diff.patch when the tree is dirty; the modules of the
                model's fit-and-predict, fit and save callables and the benchmark's
                fit-and-predict and fit callables; pyproject.toml, uv.lock and
                .python-version
  inputs/       written once preparation succeeds: sources.json, each input's location
                and byte hash and the panel's feature_run_id; the inputs as trimmed
  validation/   the validation record
  sealed_test/  the test record, when the study has a test window
```

Module copies record an uncommitted model, which `diff.patch` omits. A record is one
configuration's scores on one window: Train's backtest and evaluate files, the composed
config, the calendar, the benchmark's monthly series, fold artifacts, and
`manifest.json`, written last; a study is complete when every record has its manifest.
A fold folder holds only what the callable returned: no `fitted_values.parquet` means
none were returned, and no `model/` means no save callable.

**Comparing studies.** Records compare when they share the group protocol, the panel's
`feature_run_id` and the panel's and calendar's byte hashes, all in
`inputs/sources.json`, and the start months in each `manifest.json`. Studies differing
only in the model or its features stay comparable, since the benchmark reads calendar
features only. When `code/git_hash.txt` differs or ends in `-dirty`, compare `code/`
before scores.

Every panel a study reads carries a `feature_run_id`, minted with
`mint_run_id("feature")` (`src/fcstnyctaxi/lib/run_identity.py`) whenever the panel's
actuals are produced or changed. A prep run that only adds exogenous features writes a
new additional file and leaves the panel and its id as they are. A fresh id per run can
only split comparisons, never merge them, and the byte hash catches a reused one.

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

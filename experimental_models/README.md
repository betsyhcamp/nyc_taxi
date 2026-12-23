# Experimental models

Callables for models that are not deployed. Top-level modules serve the notebooks
under the development contract; `pipeline/` serves studies under the pipeline
contract in `src/fcstnyctaxi/models/__init__.py`, and
[`pipeline/README.md`](pipeline/README.md) is the guide to writing one. A study checks
a callable's signature, not where it lives, so `pipeline/` is a convention. The rule
that puts a callable here rather than in `src/fcstnyctaxi/models/`, stated once and
only here: **the rule is about callables, not models.** A deployed model's pipeline callable lives in
`fcstnyctaxi/models/` and ships in the image. A model used by both notebooks and
studies needs one callable of each kind, as LightGBM has.

## The two callable contracts

A callable cannot tell the two frames apart, so one module cannot serve both.

| contract    | lives in                                    | `future_x_df` is                                     | who selects columns                           |
| ----------- | ------------------------------------------- | ---------------------------------------------------- | --------------------------------------------- |
| development | top-level modules here                      | the raw `ds`-keyed fiscal calendar                   | the callable, from its own constant           |
| pipeline    | `fcstnyctaxi/models/`, and `pipeline/` here | a frame keyed `["unique_id", "ds"]`, already trimmed | the impl, from `model_settings.exog_features` |

tsbricks permits the split: `invoke_model` passes two positional arguments and the
keyword `future_x_df`, and never inspects the frame. That keyword is the one thing
both sides share, so renaming it on either side would hide the divergence.

`lightgbm_weekly_dev.py` is what the split cost: the notebooks resolve their callables
by dotted string and must keep working against a raw calendar, so the development
halves were copied here and the configs repointed. `src/fcstnyctaxi/lib/calibration.py`
is written to this contract and has no consumer under `src/`.

## "Experimental" is deployment status, not code quality

Nothing here is a draft. These models produce leaderboard numbers that inform real
decisions, and `autoets_26week` is a registered run that `compare_sidecars()`
checks later runs against. What they are not is *deployed*: they are absent from
`model_roles`, so no Training component ever resolves them, and the Train image
does not carry their dependencies.

A model leaves this directory by being chosen, not by being finished. A `pipeline/`
model moves to `src/fcstnyctaxi/models/` unchanged, since both share one contract,
and registers through Train's usual path: its config, a `model_settings` entry, the
image probe's import, and its libraries in the `train` group. A study may
name any input column as a feature, and Train only the columns of Feature's contract,
so a feature the model was chosen with joins that contract when the model moves.

No per-model tests are required while a model lives in `pipeline/`. The study
harness preflights it at every study start; its model tests are written when it moves
to `src/`. A study refuses a forecast missing any training series' week; a model that
cannot forecast some series carries its own fallback in its wrapper.

## Why the repo root

This directory sits outside `src/fcstnyctaxi/` on purpose.
`[tool.hatch.build.targets.wheel]` packages `src/fcstnyctaxi` and nothing else, so
a model here cannot reach the image by accident, and its dependencies have no
reason to enter the `train` dependency group.

The cost is that `experimental_models.*` resolves only off `sys.path`. That is
what `sys.path.insert(0, project_root)` is for in `notebooks/backtest_weekly.py`,
`notebooks/calibrate_n_estimators.py`, and `notebooks/leaderboard.py`. **That
insert is load-bearing, not vestigial.** Deleting it breaks every dotted path
beginning with `experimental_models`, and `run_config.yaml` selects one today.

`fcstnyctaxi.*` needs no such help: the editable install puts `src/` on `sys.path`
permanently, which is why these modules import `fcstnyctaxi.models._utils` and not
the reverse.

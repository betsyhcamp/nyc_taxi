import functools
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from fcstnyctaxi.lib.fold_metrics import METRIC_NAMES
from modeldev.study_config import (
    OBJECTIVE_METRICS,
    GridSamplerSettings,
    StudyConfig,
    _require_a_home,
    load_study_config,
)

LoadVariant = Callable[[dict[str, Any]], StudyConfig]


def _grid(**values: list[Any]) -> dict[str, Any]:
    """A grid sampler over the shared search space, with values replaced as given."""
    return {
        "name": "grid",
        "seed": 0,
        "grid": {"alpha": [0.01, 0.1], "depth": [2, 4]} | values,
    }


def test_the_shared_study_config_loads_with_what_the_tests_rely_on(
    load_variant: LoadVariant,
) -> None:
    """A broken fixture would read as a broken check."""
    config = load_variant({})

    assert config.test_periods is not None
    assert config.inputs.additional_exog is not None
    assert "week_sin" in config.model.features.exog_features
    assert "reference_metrics" not in config.model_fields_set
    assert config.objective.metric == "wape"
    assert set(_grid()["grid"]) == set(config.search.space)


_N_JOBS_SEARCHED = {
    "model.fixed_hyperparameters": {"freq": "W-SUN"},
    "search.space.n_jobs": {"type": "int", "low": 1, "high": 4},
}

_SCHEMA_FAULTS = [
    pytest.param(
        {"inputs.panel": "gs:///panel.parquet"}, "inputs.panel", id="gcs_no_bucket"
    ),
    pytest.param(
        {"inputs.calendar": "s3://bucket/calendar.parquet"},
        "inputs.calendar",
        id="other_url_scheme",
    ),
    pytest.param({"model.name": "Stand-In"}, "model.name", id="model_name"),
    pytest.param(
        {"model.fixed_hyperparameters.lags": [1]},
        "model.features and model.fixed_hyperparameters",
        id="name_in_features_and_fixed",
    ),
    pytest.param(
        {"model.features.depth": 3},
        "model.features and search.space",
        id="name_in_features_and_searched",
    ),
    pytest.param(
        {"model.fixed_hyperparameters.alpha": 0.1},
        "model.fixed_hyperparameters and search.space",
        id="name_in_fixed_and_searched",
    ),
    pytest.param(
        {
            "benchmark.features.window": 4,
            "benchmark.fixed_hyperparameters.window": 4,
        },
        "benchmark.features and benchmark.fixed_hyperparameters",
        id="benchmark_name_in_features_and_fixed",
    ),
    pytest.param(
        {"benchmark.save_callable": "stand_in_models.save_nothing"},
        "benchmark.save_callable",
        id="benchmark_save",
    ),
    pytest.param(
        {"benchmark.name": "stand_in"},
        "benchmark.name and model.name",
        id="role_names_equal",
    ),
    pytest.param(_N_JOBS_SEARCHED, "search.space.n_jobs", id="n_jobs_searched"),
    pytest.param(
        {
            "model.fixed_hyperparameters": {"n_jobs": 1},
            "search.space.freq": {"type": "int", "low": 1, "high": 4},
        },
        "search.space.freq",
        id="freq_searched",
    ),
    pytest.param(
        {
            "model.features": {"exog_features": ["fiscal_month", "week_sin"]},
            "search.space.lags": {"type": "int", "low": 1, "high": 52},
        },
        "search.space.lags",
        id="lags_searched",
    ),
    pytest.param(
        {"model.features.exog_features": ["fiscal_month", "unique_id"]},
        "model.features.exog_features",
        id="feature_unique_id",
    ),
    pytest.param(
        {"model.features.exog_features": ["ds"]},
        "model.features.exog_features",
        id="feature_ds",
    ),
    pytest.param(
        {"model.features.exog_features": ["y"]},
        "model.features.exog_features",
        id="feature_y",
    ),
    pytest.param(
        {"model.features.exog_features": ["week_sin", "fiscal_month", "week_sin"]},
        "model.features.exog_features",
        id="feature_repeated",
    ),
    pytest.param(
        {"search.space.alpha.high": 0.001},
        "search.space.alpha",
        id="low_not_below_high",
    ),
    pytest.param(
        {"search.space.alpha.low": 0.0}, "search.space.alpha", id="log_with_zero_low"
    ),
    pytest.param(
        {"search.space.depth.high": 8.5}, "search.space.depth", id="int_bound_a_float"
    ),
    pytest.param(
        {"search.space.alpha.high": float("inf")},
        "search.space.alpha",
        id="infinite_high",
    ),
    pytest.param(
        {"search.space.alpha.log": False, "search.space.alpha.low": float("-inf")},
        "search.space.alpha",
        id="infinite_low",
    ),
    pytest.param(
        {"search.space.depth.high": 1},
        "search.space.depth",
        id="int_low_not_below_high",
    ),
    pytest.param(
        {"search.space.depth.log": True, "search.space.depth.low": 0},
        "search.space.depth",
        id="int_log_with_zero_low",
    ),
    pytest.param(
        {"validation_periods.start_months": [202502, 202501, 202503]},
        "validation_periods.start_months",
        id="months_not_increasing",
    ),
    pytest.param(
        {"validation_periods.start_months": [202501, 202501, 202503]},
        "validation_periods.start_months",
        id="months_repeated",
    ),
    pytest.param(
        {"test_periods.forecast_horizon_months": 1},
        "test_periods.forecast_horizon_months",
        id="different_horizons",
    ),
    pytest.param(
        {
            "test_periods.start_months": None,
            "test_periods.forecast_horizon_months": 1,
        },
        "test_periods.forecast_horizon_months",
        id="different_horizons_one_window_derived",
    ),
    pytest.param(
        {"test_periods.start_months": [202503]},
        "test_periods.start_months",
        id="test_not_after_validation",
    ),
    pytest.param({"objective.metric": "mape"}, "objective.metric", id="unknown_metric"),
    pytest.param(
        {
            "objective.metric": "signed_bias_pooled",
            "reference_metrics": ["wrmae_pooled"],
        },
        "objective.metric",
        id="signed_objective",
    ),
    pytest.param(
        {"objective.horizon_weights": {}}, "objective.horizon_weights", id="no_weights"
    ),
    pytest.param(
        {"objective.horizon_weights.horizon_3": 1.0},
        "objective.horizon_weights",
        id="unknown_horizon",
    ),
    pytest.param(
        {"objective.horizon_weights.horizon_2": 0.0},
        "objective.horizon_weights",
        id="zero_weight",
    ),
    pytest.param(
        {"objective.horizon_weights.horizon_2": float("inf")},
        "objective.horizon_weights",
        id="infinite_weight",
    ),
    pytest.param(
        {"objective.horizon_weights": {"horizon_1": 1.0e308, "horizon_2": 1.0e308}},
        "objective.horizon_weights",
        id="weight_total_not_finite",
    ),
    pytest.param(
        {"reference_metrics": ["mape"]}, "reference_metrics", id="unknown_reference"
    ),
    pytest.param(
        {"reference_metrics": ["signed_bias_pooled", "signed_bias_pooled"]},
        "reference_metrics",
        id="reference_repeated",
    ),
    pytest.param(
        {"search.sampler": _grid(gamma=[1.0])},
        "search.sampler.grid",
        id="grid_key_outside_space",
    ),
    pytest.param(
        {"search.sampler": {**_grid(), "grid": {"alpha": [0.01]}}},
        "search.sampler.grid",
        id="grid_key_missing",
    ),
    pytest.param(
        {"search.sampler": _grid(alpha=[0.01, 2.0])},
        "search.sampler.grid.alpha",
        id="grid_out_of_range",
    ),
    pytest.param(
        {"search.sampler": _grid(depth=[2, 4.5])},
        "search.sampler.grid.depth",
        id="grid_float_in_int",
    ),
    pytest.param(
        {"search.sampler": _grid(depth=[])},
        "search.sampler.grid.depth",
        id="grid_empty",
    ),
    pytest.param(
        {"search.sampler": _grid(depth=[2, 2])},
        "search.sampler.grid.depth",
        id="grid_repeated",
    ),
    pytest.param(
        {"search.sampler.seed": -1}, "search.sampler.tpe.seed", id="negative_seed"
    ),
    pytest.param(
        {"search.sampler.seed": 2**32}, "search.sampler.tpe.seed", id="seed_too_large"
    ),
    pytest.param(
        {"search.sampler": {"name": "random", "seed": -1}},
        "search.sampler.random.seed",
        id="negative_random_seed",
    ),
    pytest.param(
        {"search.sampler": _grid() | {"seed": -1}},
        "search.sampler.grid.seed",
        id="negative_grid_seed",
    ),
    pytest.param(
        {"search.sampler.n_startup_trials": -1},
        "search.sampler.tpe.n_startup_trials",
        id="negative_startup_trials",
    ),
    pytest.param({"search.n_trials": 0}, "search.n_trials", id="no_trials"),
    pytest.param({"fold_artifacts": []}, "fold_artifacts", id="fold_artifacts_empty"),
    pytest.param(
        {"fold_artifacts": [date(2025, 1, 12), date(2025, 1, 5)]},
        "fold_artifacts",
        id="fold_artifacts_not_increasing",
    ),
    pytest.param(
        {"model.features.lags": [date(2025, 1, 1)]},
        "model.features",
        id="feature_argument_a_date",
    ),
    pytest.param(
        {"model.features.lags": {1: [1]}},
        "model.features",
        id="feature_argument_with_an_integer_key",
    ),
    pytest.param(
        {"model.fixed_hyperparameters.alpha_start": date(2025, 1, 1)},
        "model.fixed_hyperparameters",
        id="fixed_hyperparameter_a_date",
    ),
]


@pytest.mark.parametrize(("edits", "field"), _SCHEMA_FAULTS)
def test_each_schema_check_refuses_its_fault_naming_the_field(
    load_variant: LoadVariant, edits: dict[str, Any], field: str
) -> None:
    """A study refused at load names the field to fix, rather than failing hours in."""
    with pytest.raises(ValidationError, match=re.escape(field)):
        load_variant(edits)


def test_the_objective_among_the_default_reference_metrics_names_the_defaults(
    load_variant: LoadVariant,
) -> None:
    """The author never wrote the defaults, so the message says where they came from."""
    with pytest.raises(
        ValidationError,
        match=re.escape(
            "default reference_metrics ['wrmae_pooled', 'signed_bias_pooled']"
        ),
    ):
        load_variant({"objective.metric": "wrmae_pooled"})


def test_the_objective_among_listed_reference_metrics_names_the_field(
    load_variant: LoadVariant,
) -> None:
    """Evaluate refuses a metric named twice, so the file is refused at load instead."""
    with pytest.raises(
        ValidationError,
        match=re.escape("reference_metrics names objective.metric 'wape'"),
    ):
        load_variant({"reference_metrics": ["wape", "wrmae_pooled"]})


def test_an_unknown_nested_key_is_refused(load_variant: LoadVariant) -> None:
    """A misspelled key would otherwise leave its field at the default."""
    with pytest.raises(ValidationError, match=r"model\.unknown_key\n  Extra inputs"):
        load_variant({"model.unknown_key": 1})


def _written_in(
    texts: dict[str, str], dotted: str, files: tuple[str, ...]
) -> dict[str, str]:
    """``texts`` with ``dotted`` written in exactly ``files``, holding its shared
    value, or null when neither text holds it."""
    data = {name: yaml.safe_load(text) for name, text in texts.items()}
    *parents, leaf = dotted.split(".")
    value = None
    for mapping in data.values():
        value = functools.reduce(dict.__getitem__, parents, mapping).pop(leaf, value)
    for name in files:
        functools.reduce(dict.__getitem__, parents, data[name])[leaf] = value
    return {name: yaml.safe_dump(mapping) for name, mapping in data.items()}


@pytest.mark.parametrize(
    ("dotted", "files", "named"),
    [
        ("objective", ("study",), "study.yaml"),
        ("fold_artifacts", ("protocol",), "group_protocol.yaml"),
        ("objective", ("study", "protocol"), "study.yaml"),
        ("inputs.panel", ("study",), "study.yaml"),
        ("fold_artefacts", ("study",), "study.yaml"),
    ],
    ids=[
        "protocol_key_in_the_study_file",
        "study_key_in_the_protocol",
        "key_in_both_files",
        "panel_in_the_study_file",
        "misspelled_key",
    ],
)
def test_a_key_outside_its_files_tuple_is_refused_naming_the_file(
    study_file_yaml: str,
    group_protocol_yaml: str,
    load_study_text: Callable[..., StudyConfig],
    dotted: str,
    files: tuple[str, ...],
    named: str,
) -> None:
    """The merge would silently override or ignore a key written in the wrong file."""
    texts = _written_in(
        {"study": study_file_yaml, "protocol": group_protocol_yaml}, dotted, files
    )

    with pytest.raises(ValueError, match=rf"/{re.escape(named)} holds \['{dotted}'\]"):
        load_study_text(texts["study"], texts["protocol"])


def test_a_missing_benchmark_is_refused(
    study_file_yaml: str,
    group_protocol_yaml: str,
    load_study_text: Callable[..., StudyConfig],
) -> None:
    """Every study is compared with a benchmark its group protocol declares."""
    data = yaml.safe_load(group_protocol_yaml)
    del data["benchmark"]

    with pytest.raises(ValidationError, match=r"benchmark\n  Field required"):
        load_study_text(study_file_yaml, yaml.safe_dump(data, sort_keys=False))


def test_a_repeated_key_is_refused(
    study_file_yaml: str, load_study_text: Callable[..., StudyConfig]
) -> None:
    """PyYAML keeps the last of a repeated key, so the study would run only that one."""
    space = "  space:\n"
    assert study_file_yaml.count(space) == 1
    repeated = study_file_yaml.replace(
        space, space + "    alpha: {type: float, low: 0.5, high: 0.9}\n"
    )

    with pytest.raises(ValueError, match="duplicate config key 'alpha'"):
        load_study_text(repeated)


def test_a_local_path_and_no_test_window_are_accepted(
    load_variant: LoadVariant, tmp_path: Path
) -> None:
    """An input may be a local path, and a study need not hold test months."""
    config = load_variant({"inputs.panel": "data/panel.parquet", "test_periods": None})

    assert config.inputs.panel == str(tmp_path / "data" / "panel.parquet")
    assert config.test_periods is None


def test_a_local_path_resolves_from_the_file_naming_it(
    study_file_yaml: str,
    group_protocol_yaml: str,
    stand_in_homes: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One study file reads the same data from the command, a notebook or any folder."""
    protocol = yaml.safe_load(group_protocol_yaml)
    protocol["inputs"] = {
        "panel": "../panel.parquet",
        "calendar": "../calendar.parquet",
    }
    (tmp_path / "group").mkdir()
    (tmp_path / "group" / "group_protocol.yaml").write_text(yaml.safe_dump(protocol))
    study = yaml.safe_load(study_file_yaml)
    study["group_protocol"] = "group/group_protocol.yaml"
    study["inputs"]["additional_exog"] = "data/additional_exog.parquet"
    (tmp_path / "study.yaml").write_text(yaml.safe_dump(study))
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")

    config = load_study_config(Path("..") / "study.yaml")

    assert config.group_protocol == str(tmp_path / "group" / "group_protocol.yaml")
    assert config.inputs.panel == str(tmp_path / "panel.parquet")
    assert config.inputs.calendar == str(tmp_path / "calendar.parquet")
    assert config.inputs.additional_exog == str(
        tmp_path / "data" / "additional_exog.parquet"
    )


def test_an_absolute_path_is_used_as_written(
    load_variant: LoadVariant, tmp_path: Path
) -> None:
    """Only a relative path is rewritten; resolving would collapse this one's ``..``."""
    written = str(tmp_path / "data" / ".." / "panel.parquet")

    assert load_variant({"inputs.panel": written}).inputs.panel == written


def test_any_column_an_input_may_carry_is_a_feature(load_variant: LoadVariant) -> None:
    """Which input holds a name is known only once the inputs are read."""
    config = load_variant({"model.features.exog_features": ["is_quarter_end"]})

    assert config.model.features.exog_features == ["is_quarter_end"]


def test_a_file_feature_loads_without_its_input(load_variant: LoadVariant) -> None:
    """Preparing the study, not loading it, finds the input each feature comes from."""
    config = load_variant({"inputs.additional_exog": None})

    assert "week_sin" in config.model.features.exog_features


@pytest.mark.parametrize(
    "windows",
    [
        ("validation_periods",),
        ("test_periods",),
        ("validation_periods", "test_periods"),
    ],
    ids=["validation", "test", "both"],
)
def test_a_window_may_derive_its_start_months(
    load_variant: LoadVariant, windows: tuple[str, ...]
) -> None:
    """Derived months are known only from the panel, so no order is checked at load."""
    config = load_variant({f"{window}.start_months": None for window in windows})

    for window in windows:
        assert getattr(config, window).start_months is None


@pytest.mark.parametrize("metric", OBJECTIVE_METRICS)
def test_each_objective_metric_is_a_registry_metric_a_study_may_minimize(
    load_variant: LoadVariant, metric: str
) -> None:
    """An allowlisted name the registry lacks would load, then fail at scoring."""
    config = load_variant({"objective.metric": metric, "reference_metrics": []})

    assert metric in METRIC_NAMES
    assert config.objective.metric == metric


def test_the_signed_metrics_remain_reference_metrics(load_variant: LoadVariant) -> None:
    """A signed bias is worth reading beside the objective, though never minimized."""
    signed = [name for name in METRIC_NAMES if name not in OBJECTIVE_METRICS]

    config = load_variant({"reference_metrics": signed})

    assert signed
    assert config.reference_metrics == signed


def test_an_integer_in_a_float_ranges_grid_is_accepted(
    load_variant: LoadVariant,
) -> None:
    """Strict validation takes an integer for a float bound, so a grid does too."""
    config = load_variant({"search.sampler": _grid(alpha=[1, 0.5])})

    assert isinstance(config.search.sampler, GridSamplerSettings)
    assert config.search.sampler.grid["alpha"] == [1, 0.5]


def test_flow_and_block_style_load_equal_configs(
    study_file_yaml: str, load_study_text: Callable[..., StudyConfig]
) -> None:
    """YAML style is presentation, so it must not change what a file means."""
    flow = yaml.safe_dump(
        yaml.safe_load(study_file_yaml), default_flow_style=True, sort_keys=False
    )

    assert flow.startswith("{group_protocol: group_protocol.yaml, inputs: {")
    assert load_study_text(flow) == load_study_text(study_file_yaml)


def test_a_yaml_list_loads_in_each_sequence_field(load_variant: LoadVariant) -> None:
    """Strict validation refuses a YAML list for a tuple field."""
    artifacts = [date(2025, 1, 5), date(2025, 1, 12)]
    config = load_variant(
        {
            "reference_metrics": ["wrmae_pooled"],
            "model.features.exog_features": ["fiscal_month", "week_sin"],
            "fold_artifacts": artifacts,
        }
    )

    assert config.reference_metrics == ["wrmae_pooled"]
    assert config.model.features.exog_features == ["fiscal_month", "week_sin"]
    assert config.fold_artifacts == artifacts


def test_strict_loading_reaches_the_nested_train_class(
    load_variant: LoadVariant,
) -> None:
    """EvaluationPeriods is lax on its own, and would read 2.0 as 2."""
    with pytest.raises(
        ValidationError, match="validation_periods.forecast_horizon_months"
    ):
        load_variant({"validation_periods.forecast_horizon_months": 2.0})


@pytest.mark.parametrize(
    ("edits", "path", "spelling"),
    [
        ({"search.space.alpha.low": "1e-8"}, "search.space.alpha.low", "1.0e-08"),
        (
            {"model.fixed_hyperparameters.tolerance": "1e-8"},
            "model.fixed_hyperparameters.tolerance",
            "1.0e-08",
        ),
        ({"model.features.lags": [1, "1e-8"]}, "model.features.lags[1]", "1.0e-08"),
        ({"search.space.depth.high": "3e3"}, "search.space.depth.high", "3000"),
        (
            {"model.fixed_hyperparameters.tolerance": "inf"},
            "model.fixed_hyperparameters.tolerance",
            ".inf",
        ),
    ],
    ids=["search_range", "fixed", "feature_list", "integer_valued", "infinity"],
)
def test_text_yaml_reads_as_no_float_is_refused_with_yamls_rule(
    load_variant: LoadVariant, edits: dict[str, Any], path: str, spelling: str
) -> None:
    """PyYAML reads 1e-8 as text, which would reach an Any field unconverted."""
    with pytest.raises(ValueError, match=re.escape(f"{path} is the text")) as error:
        load_variant(edits)

    assert (
        f"If a number was meant, write {spelling}, since YAML reads a float only "
        "with a dot" in str(error.value)
    )


@pytest.mark.parametrize(
    ("edits", "path"),
    [
        (
            {"validation_periods.start_months": ["202501", 202502, 202503]},
            "validation_periods.start_months[0]",
        ),
        (
            {"model.fixed_hyperparameters.n_jobs": "1"},
            "model.fixed_hyperparameters.n_jobs",
        ),
    ],
    ids=["start_month", "fixed"],
)
def test_a_quoted_number_is_refused_with_drop_the_quotes(
    load_variant: LoadVariant, edits: dict[str, Any], path: str
) -> None:
    """A quoted number in fixed_hyperparameters reaches the model as text."""
    with pytest.raises(
        ValueError, match=re.escape(f"{path} is the text") + ".*drop the quotes"
    ):
        load_variant(edits)


def test_numeric_looking_text_is_refused_with_unquoting_offered_only_if_meant(
    load_variant: LoadVariant,
) -> None:
    """A name may be meant as text, so dropping its quotes is advice, not an order."""
    with pytest.raises(ValueError) as error:
        load_variant({"model.name": "123"})

    message = str(error.value)
    assert "model.name is the text '123'" in message
    assert "numeric-looking text is refused anywhere in the file" in message
    assert message.endswith("If a number was meant, drop the quotes.")


# ================================================
# The callable checks: homes, resolving, and the endpoint's signature
# ================================================

# The benchmark's save_callable is refused by the schema, before any callable check.
_CALLABLE_FIELDS = [
    "model.fit_predict_callable",
    "model.fit_callable",
    "model.save_callable",
    "benchmark.fit_predict_callable",
    "benchmark.fit_callable",
]
_ZERO_SHOT = {
    "model.fit_predict_callable": "stand_in_models.zero_shot_fit_predict",
    "model.fit_callable": None,
    "model.features": {"exog_features": []},
    "model.fixed_hyperparameters": {"freq": "W-SUN", "revision": "main"},
    "search.space": {"context_length": {"type": "int", "low": 16, "high": 128}},
}


@pytest.mark.parametrize("home", ["fcstnyctaxi.models", "experimental_models.pipeline"])
def test_the_homes_check_accepts_a_path_under_each_shipped_home_as_text(
    home: str,
) -> None:
    """Compared as text, so a module that does not exist passes the homes check."""
    _require_a_home("model.fit_callable", f"{home}.not_a_module.fit")


def test_the_shipped_homes_refuse_the_stand_in_models() -> None:
    """Tests add the stand-ins' module to the homes; the shipped constant must not."""
    with pytest.raises(ValueError, match="outside"):
        _require_a_home("model.fit_callable", "stand_in_models.delegating_fit")


@pytest.mark.parametrize("field", _CALLABLE_FIELDS)
@pytest.mark.parametrize(
    "dotted_path",
    [
        "experimental_models.auto_ets.auto_ets_weekly",
        "fcstnyctaxi.models_old.xgboost_weekly.xgboost_weekly",
        "not_a_package.not_a_module.fit",
    ],
    ids=["development_contract", "look_alike_prefix", "missing_outside_homes"],
)
def test_a_callable_outside_every_home_is_refused_before_import(
    load_variant: LoadVariant, field: str, dotted_path: str
) -> None:
    """A missing module refused by the homes check, not an import, proves the order."""
    with pytest.raises(
        ValueError, match=re.escape(f"{field} {dotted_path!r} is outside")
    ) as error:
        load_variant({field: dotted_path})

    assert "pipeline contract" in str(error.value)


@pytest.mark.parametrize("field", _CALLABLE_FIELDS)
@pytest.mark.parametrize(
    ("dotted_path", "raised"),
    [
        ("experimental_models.pipeline.not_a_module.fit", "No module named"),
        ("stand_in_models.not_a_callable", "has no attribute"),
    ],
    ids=["missing_module", "missing_attribute"],
)
def test_a_callable_that_does_not_resolve_is_refused_naming_the_field(
    load_variant: LoadVariant, field: str, dotted_path: str, raised: str
) -> None:
    """dynamic_import's own error reaches the author, under the field that names it."""
    with pytest.raises(
        ValueError, match=re.escape(f"{field} {dotted_path!r} does not resolve")
    ) as error:
        load_variant({field: dotted_path})

    assert raised in str(error.value)


def test_a_callable_path_without_a_dot_is_refused_naming_the_field(
    load_variant: LoadVariant,
) -> None:
    """A path with no module part is under no home, so it never reaches the import."""
    with pytest.raises(
        ValueError, match=re.escape("model.save_callable 'stand_in_models'")
    ):
        load_variant({"model.save_callable": "stand_in_models"})


def test_a_loose_callable_without_a_fit_is_refused(load_variant: LoadVariant) -> None:
    """Its **kwargs would swallow a misspelled hyperparameter."""
    with pytest.raises(
        ValueError, match="declare the fit callable, or make the callable strict"
    ):
        load_variant(
            {
                "model.fit_predict_callable": "stand_in_models.loose_fit_predict",
                "model.fit_callable": None,
            }
        )


def test_a_loose_benchmark_without_a_fit_is_refused(
    load_variant: LoadVariant,
) -> None:
    """The benchmark's endpoint is held to the model's rule."""
    with pytest.raises(
        ValueError,
        match=re.escape("benchmark.fit_predict_callable 'stand_in_models.loose")
        + ".*declare the fit callable, or make the callable strict",
    ):
        load_variant(
            {"benchmark.fit_predict_callable": "stand_in_models.loose_fit_predict"}
        )


def test_a_benchmark_thread_count_above_1_is_refused_beside_a_model_at_1(
    load_variant: LoadVariant,
) -> None:
    """The benchmark's own settings decide its n_jobs, not the model's."""
    with pytest.raises(
        ValueError, match="would run n_jobs=2.*benchmark.fixed_hyperparameters.n_jobs"
    ):
        load_variant(
            {
                "model.fixed_hyperparameters.n_jobs": 1,
                "benchmark.fit_predict_callable": (
                    "stand_in_models.threaded_mean_fit_predict"
                ),
            }
        )


def test_a_required_benchmark_parameter_names_the_benchmarks_field(
    load_variant: LoadVariant,
) -> None:
    """The fix goes in the benchmark's block, so the message says so."""
    with pytest.raises(
        ValueError,
        match=re.escape("requires ['freq']")
        + ".*"
        + re.escape("set them in benchmark.fixed_hyperparameters"),
    ):
        load_variant({"benchmark.fixed_hyperparameters": {}})


def test_the_delegating_pair_is_checked_against_its_fit(
    load_variant: LoadVariant,
) -> None:
    """The wrapper passes **hyperparameters on, so the strict fit is the endpoint."""
    config = load_variant({"model.save_callable": "stand_in_models.save_nothing"})

    assert config.model.fit_callable == "stand_in_models.delegating_fit"


def test_a_zero_shot_callable_with_no_fit_and_no_n_jobs_is_accepted(
    load_variant: LoadVariant,
) -> None:
    """A strict fit-and-predict is its own endpoint, with nothing to fit or thread."""
    config = load_variant(_ZERO_SHOT)

    assert set(config.search.space) == {"context_length"}


@pytest.mark.parametrize(
    "edits",
    [
        {"model.features.window": 4},
        {"model.fixed_hyperparameters.gamma": 1.0},
        {"search.space.gamma": {"type": "float", "low": 0.1, "high": 1.0}},
        {"benchmark.features.window": 4},
        {"benchmark.fixed_hyperparameters.gamma": 1.0},
    ],
    ids=["features", "fixed", "searched", "benchmark_features", "benchmark_fixed"],
)
def test_a_name_the_endpoint_lacks_is_refused(
    load_variant: LoadVariant, edits: dict[str, Any]
) -> None:
    """A misspelled hyperparameter fails at load rather than at the first fit."""
    place = next(iter(edits)).rsplit(".", 1)[0]
    with pytest.raises(
        ValueError, match=re.escape(f"{place} names ['") + ".*does not take"
    ):
        load_variant(edits)


@pytest.mark.parametrize(
    "edits",
    [
        {"model.fixed_hyperparameters.train_df": 1},
        {"model.fixed_hyperparameters.exog_df": 1},
        _ZERO_SHOT | {"model.fixed_hyperparameters.horizon": 1},
        _ZERO_SHOT | {"model.fixed_hyperparameters.future_x_df": 1},
    ],
    ids=["train_df", "exog_df", "horizon", "future_x_df"],
)
def test_a_data_parameter_is_refused_as_a_hyperparameter(
    load_variant: LoadVariant, edits: dict[str, Any]
) -> None:
    """The harness passes these itself; a hyperparameter of the same name collides."""
    name = next(reversed(edits)).rsplit(".", 1)[1]
    with pytest.raises(
        ValueError, match=re.escape(f"model.fixed_hyperparameters names ['{name}']")
    ):
        load_variant(edits)


def test_a_thread_count_defaulting_above_1_is_refused_unless_fixed_at_1(
    load_variant: LoadVariant,
) -> None:
    """LightGBM uses as many threads as asked, which makes a run irreproducible."""
    threaded = {"model.fit_callable": "stand_in_models.threaded_fit"}
    with pytest.raises(ValueError, match="would run n_jobs=2"):
        load_variant(threaded | {"model.fixed_hyperparameters": {"freq": "W-SUN"}})

    config = load_variant(threaded)

    assert config.model.fixed_hyperparameters["n_jobs"] == 1


def test_a_fixed_thread_count_above_1_is_refused(load_variant: LoadVariant) -> None:
    """The fixed value wins over the signature's default, so it is checked too."""
    with pytest.raises(ValueError, match="model.fixed_hyperparameters.n_jobs to 1"):
        load_variant({"model.fixed_hyperparameters.n_jobs": 2})


@pytest.mark.parametrize("field", _CALLABLE_FIELDS)
def test_a_path_to_something_not_callable_is_refused(
    load_variant: LoadVariant, field: str
) -> None:
    """A module imports cleanly and fails only when the study first calls it."""
    with pytest.raises(
        ValueError,
        match=re.escape(f"{field} 'stand_in_models.pd' is not callable"),
    ):
        load_variant({field: "stand_in_models.pd"})


def test_a_required_parameter_the_study_does_not_supply_is_refused(
    load_variant: LoadVariant,
) -> None:
    """The fit has no default for freq, so it would fail at its first call."""
    with pytest.raises(ValueError, match=re.escape("requires ['freq']")):
        load_variant({"model.fixed_hyperparameters": {"n_jobs": 1}})


def test_a_strict_wrapper_of_a_declared_fit_must_take_every_hyperparameter(
    load_variant: LoadVariant,
) -> None:
    """tsbricks hands the wrapper the hyperparameters first; it would refuse lags."""
    with pytest.raises(
        ValueError,
        match=re.escape(
            "model.features names ['lags'], which model.fit_predict_callable"
        ),
    ):
        load_variant(
            {"model.fit_predict_callable": "stand_in_models.zero_shot_fit_predict"}
        )


def test_a_benchmarks_strict_wrapper_of_a_declared_fit_must_take_its_names(
    load_variant: LoadVariant,
) -> None:
    """The benchmark's wrapper receives its hyperparameters first, as the model's."""
    with pytest.raises(
        ValueError,
        match=re.escape(
            "benchmark.fixed_hyperparameters names ['n_jobs'], which "
            "benchmark.fit_predict_callable"
        ),
    ):
        load_variant(
            {
                "benchmark.fit_predict_callable": (
                    "stand_in_models.zero_shot_fit_predict"
                ),
                "benchmark.fit_callable": "stand_in_models.delegating_fit",
                "benchmark.fixed_hyperparameters.n_jobs": 1,
            }
        )


def test_a_thread_count_among_the_feature_arguments_is_checked(
    load_variant: LoadVariant,
) -> None:
    """The fit receives n_jobs from either place, so either must hold 1."""
    with pytest.raises(ValueError, match="would run n_jobs=2"):
        load_variant(
            {
                "model.features.n_jobs": 2,
                "model.fixed_hyperparameters": {"freq": "W-SUN"},
            }
        )


@pytest.mark.parametrize("n_jobs", [True, 1.0], ids=["boolean", "float"])
def test_a_thread_count_equal_to_1_but_not_the_integer_is_refused(
    load_variant: LoadVariant, n_jobs: Any
) -> None:
    """True and 1.0 compare equal to 1, though a library may not read them as 1."""
    with pytest.raises(ValueError, match="model.fixed_hyperparameters.n_jobs to 1"):
        load_variant({"model.fixed_hyperparameters.n_jobs": n_jobs})

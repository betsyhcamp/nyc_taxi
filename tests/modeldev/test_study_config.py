import re
from collections.abc import Callable
from datetime import date
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from modeldev.study_config import GridSamplerSettings, StudyConfig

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
    assert set(_grid()["grid"]) == set(config.search_space)


_N_JOBS_SEARCHED = {
    "model.fixed_hyperparameters": {"freq": "W-SUN"},
    "search_space.n_jobs": {"type": "int", "low": 1, "high": 4},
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
        "model.features and search_space",
        id="name_in_features_and_searched",
    ),
    pytest.param(
        {"model.fixed_hyperparameters.alpha": 0.1},
        "model.fixed_hyperparameters and search_space",
        id="name_in_fixed_and_searched",
    ),
    pytest.param(_N_JOBS_SEARCHED, "search_space.n_jobs", id="n_jobs_searched"),
    pytest.param(
        {"model.features.exog_features": ["not_a_column"]},
        "model.features.exog_features",
        id="exog_outside_trains_rule",
    ),
    pytest.param(
        {"inputs.additional_exog": None},
        "inputs.additional_exog",
        id="additional_exog_without_its_input",
    ),
    pytest.param(
        {"search_space.alpha.high": 0.001},
        "search_space.alpha",
        id="low_not_below_high",
    ),
    pytest.param(
        {"search_space.alpha.low": 0.0}, "search_space.alpha", id="log_with_zero_low"
    ),
    pytest.param(
        {"search_space.depth.high": 8.5}, "search_space.depth", id="int_bound_a_float"
    ),
    pytest.param(
        {"validation_periods.start_months": None},
        "validation_periods.start_months",
        id="validation_months_not_listed",
    ),
    pytest.param(
        {"test_periods.start_months": None},
        "test_periods.start_months",
        id="test_months_not_listed",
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
        {"test_periods.start_months": [202503]},
        "test_periods.start_months",
        id="test_not_after_validation",
    ),
    pytest.param({"objective.metric": "mape"}, "objective.metric", id="unknown_metric"),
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
        {"reference_metrics": ["mape"]}, "reference_metrics", id="unknown_reference"
    ),
    pytest.param(
        {"reference_metrics": ["signed_bias_pooled", "signed_bias_pooled"]},
        "reference_metrics",
        id="reference_repeated",
    ),
    pytest.param(
        {"sampler": _grid(gamma=[1.0])}, "sampler.grid", id="grid_key_outside_space"
    ),
    pytest.param(
        {"sampler": {**_grid(), "grid": {"alpha": [0.01]}}},
        "sampler.grid",
        id="grid_key_missing",
    ),
    pytest.param(
        {"sampler": _grid(alpha=[0.01, 2.0])},
        "sampler.grid.alpha",
        id="grid_out_of_range",
    ),
    pytest.param(
        {"sampler": _grid(depth=[2, 4.5])}, "sampler.grid.depth", id="grid_float_in_int"
    ),
    pytest.param({"sampler": _grid(depth=[])}, "sampler.grid.depth", id="grid_empty"),
    pytest.param(
        {"sampler": _grid(depth=[2, 2])}, "sampler.grid.depth", id="grid_repeated"
    ),
    pytest.param({"n_trials": 0}, "n_trials", id="no_trials"),
    pytest.param({"fold_artifacts": []}, "fold_artifacts", id="fold_artifacts_empty"),
    pytest.param(
        {"fold_artifacts": [date(2025, 1, 12), date(2025, 1, 5)]},
        "fold_artifacts",
        id="fold_artifacts_not_increasing",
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


@pytest.mark.parametrize("dotted", ["unknown_key", "model.unknown_key"])
def test_an_unknown_key_is_refused(load_variant: LoadVariant, dotted: str) -> None:
    """A misspelled key would otherwise leave its field at the default."""
    with pytest.raises(ValidationError, match=rf"{re.escape(dotted)}\n  Extra inputs"):
        load_variant({dotted: 1})


def test_a_local_path_and_no_test_window_are_accepted(
    load_variant: LoadVariant,
) -> None:
    """An input may be a local path, and a study need not hold test months."""
    config = load_variant({"inputs.panel": "data/panel.parquet", "test_periods": None})

    assert config.inputs.panel == "data/panel.parquet"
    assert config.test_periods is None


def test_an_integer_in_a_float_ranges_grid_is_accepted(
    load_variant: LoadVariant,
) -> None:
    """Strict validation takes an integer for a float bound, so a grid does too."""
    config = load_variant({"sampler": _grid(alpha=[1, 0.5])})

    assert isinstance(config.sampler, GridSamplerSettings)
    assert config.sampler.grid["alpha"] == [1, 0.5]


def test_flow_and_block_style_load_equal_configs(
    study_config_yaml: str, load_study_text: Callable[[str], StudyConfig]
) -> None:
    """YAML style is presentation, so it must not change what a file means."""
    flow = yaml.safe_dump(
        yaml.safe_load(study_config_yaml), default_flow_style=True, sort_keys=False
    )

    assert flow.startswith("{inputs: {")
    assert load_study_text(flow) == load_study_text(study_config_yaml)


def test_a_yaml_list_loads_in_each_sequence_field(load_variant: LoadVariant) -> None:
    """Strict validation refuses a YAML list for a tuple field."""
    artifacts = [date(2025, 1, 5), date(2025, 1, 12)]
    config = load_variant(
        {"reference_metrics": ["wrmae_pooled"], "fold_artifacts": artifacts}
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
        ({"search_space.alpha.low": "1e-8"}, "search_space.alpha.low", "1.0e-08"),
        (
            {"model.fixed_hyperparameters.tolerance": "1e-8"},
            "model.fixed_hyperparameters.tolerance",
            "1.0e-08",
        ),
        ({"model.features.lags": [1, "1e-8"]}, "model.features.lags[1]", "1.0e-08"),
        ({"search_space.depth.high": "3e3"}, "search_space.depth.high", "3000"),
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

    assert f"write {spelling}, since YAML reads a float only with a dot" in str(
        error.value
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


@pytest.mark.parametrize(
    ("edits", "expected"),
    [
        ({"objective.metric": "wrmae_pooled", "reference_metrics": ["wape"]}, True),
        ({"reference_metrics": ["wrmae_pooled"]}, True),
        ({"reference_metrics": ["signed_bias_pooled"]}, False),
    ],
    ids=["relative_objective", "relative_reference", "both_absolute"],
)
def test_needs_benchmark_when_the_objective_or_a_reference_is_relative(
    load_variant: LoadVariant, edits: dict[str, Any], expected: bool
) -> None:
    """A relative metric scores against naive, whose row the study must then run."""
    assert load_variant(edits).needs_benchmark is expected

"""A study file and its group protocol: their schema, strict loader, and checks on the
code they name."""

import inspect
import itertools
import math
import re
import sys
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from tsbricks.runner import dynamic_import
from yaml.representer import SafeRepresenter

from modeldev._train import (
    METRIC_NAMES,
    PANEL_REQUIRED_COLUMNS,
    EvaluationPeriods,
    StorageSettings,
    Tiering,
    Weighting,
    _load_config_file,
)

# Strict here as well as at load, for direct construction; only the strict load call
# reaches the nested EvaluationPeriods, a lax Train class. ser_json_inf_nan keeps the
# resolved study telling infinity and NaN in an Any field from null; by default all
# dump as null.
# Pydantic reads it from the model dumped, StudyConfig, for every nested model.
_SCHEMA = ConfigDict(
    frozen=True, extra="forbid", strict=True, ser_json_inf_nan="constants"
)
_URL_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_GCS_URI = re.compile(r"^gs://[^/]+/.+")
# Names refused from search.space, each with its reason.
_UNSEARCHABLE = {
    "n_jobs": "set it in model.fixed_hyperparameters",
    "freq": (
        "it is a frequency alias, which a numeric range cannot produce; set it in "
        "model.fixed_hyperparameters"
    ),
    "lags": (
        "it is a list, which a numeric range cannot produce; set it in model.features"
    ),
}
_JSON_SCALARS = (str, int, float, bool, type(None))
# Optuna 4.6.0 refuses a sampler seed outside 0 to 2**32 - 1.
_MAX_SEED = 2**32 - 1


def _require_json_shapes(value: Any, path: str) -> None:
    """Refuse what the hash's JSON would not tell apart from another value, such as a
    date, a set or a mapping with non-text keys."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(
                    f"{path or 'A mapping'} has the {type(key).__name__} key {key!r}; "
                    "keys must be text."
                )
            _require_json_shapes(item, f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _require_json_shapes(item, f"{path}[{index}]")
    elif not isinstance(value, _JSON_SCALARS):
        raise ValueError(
            f"{path} is a {type(value).__name__}; a value here must be text, a number, "
            "a boolean, null, a list or a mapping with text keys."
        )


class StudyInputs(BaseModel):
    model_config = _SCHEMA

    panel: str
    calendar: str
    additional_exog: str | None = None

    @field_validator("panel", "calendar", "additional_exog")
    @classmethod
    def _is_a_gcs_uri_or_a_local_path(cls, location: str | None) -> str | None:
        """Refuse a URI with no bucket, and any URL scheme but gs."""
        if (
            location is not None
            and _URL_SCHEME.match(location)
            and not _GCS_URI.match(location)
        ):
            raise ValueError(
                f"{location!r} is neither gs://<bucket>/<path> nor a local path."
            )
        return location


class StudyFeatures(BaseModel):
    """``exog_features``, and the feature-engineering arguments as extra keys."""

    model_config = ConfigDict(frozen=True, extra="allow", strict=True)

    exog_features: list[str] = Field(default_factory=list)

    @field_validator("exog_features")
    @classmethod
    def _are_named_once_and_not_panel_columns(cls, features: list[str]) -> list[str]:
        """Any input column may be a feature; which input holds each is checked once
        the inputs are read."""
        panel = sorted(set(features) & set(PANEL_REQUIRED_COLUMNS))
        if panel:
            raise ValueError(
                f"names {panel}, among the panel's columns "
                f"{list(PANEL_REQUIRED_COLUMNS)}; the exogenous frame is joined onto "
                "the panel, so no feature may be one."
            )
        # Train accepts a repeat, and a fit then sees two columns with one name.
        repeated = sorted({name for name in features if features.count(name) > 1})
        if repeated:
            raise ValueError(f"repeats {repeated}; name each feature once.")
        return features

    @model_validator(mode="after")
    def _arguments_have_json_shapes(self) -> "StudyFeatures":
        _require_json_shapes(self.arguments, "")
        return self

    @property
    def arguments(self) -> dict[str, Any]:
        """The feature-engineering arguments, such as ``lags``."""
        return dict(self.model_extra or {})


class StudyModel(BaseModel):
    model_config = _SCHEMA

    name: str = Field(pattern=r"^[a-z0-9_]+$")
    fit_predict_callable: str
    fit_callable: str | None = None
    save_callable: str | None = None
    features: StudyFeatures
    fixed_hyperparameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("fixed_hyperparameters")
    @classmethod
    def _values_have_json_shapes(cls, fixed: dict[str, Any]) -> dict[str, Any]:
        _require_json_shapes(fixed, "")
        return fixed


def _require_a_range(low: float, high: float, log: bool) -> None:
    """Refuse bounds holding a single value, or a log range reaching zero."""
    if not low < high:
        raise ValueError(
            f"low {low} is not below high {high}; a single value belongs in "
            "model.fixed_hyperparameters."
        )
    if log and low <= 0:
        raise ValueError(f"log needs low above 0, and low is {low}.")


class FloatRange(BaseModel):
    model_config = _SCHEMA

    type: Literal["float"]
    low: float = Field(allow_inf_nan=False)
    high: float = Field(allow_inf_nan=False)
    log: bool = False

    @model_validator(mode="after")
    def _is_a_range(self) -> "FloatRange":
        _require_a_range(self.low, self.high, self.log)
        return self


class IntRange(BaseModel):
    model_config = _SCHEMA

    type: Literal["int"]
    low: int
    high: int
    log: bool = False

    @model_validator(mode="after")
    def _is_a_range(self) -> "IntRange":
        _require_a_range(self.low, self.high, self.log)
        return self


def _listed_months(field: str, periods: EvaluationPeriods) -> list[int] | None:
    """A window's listed start months, refused unless strictly increasing; None
    when the window derives them."""
    months = periods.start_months
    if months is not None and any(
        later <= earlier for earlier, later in itertools.pairwise(months)
    ):
        raise ValueError(f"{field}.start_months {months} is not strictly increasing.")
    return months


OBJECTIVE_METRICS: tuple[str, ...] = ("wape", "wrmae_pooled", "wrmae_per_series")
"""The metrics a search may minimize, each falling as forecast error falls. A signed
bias metric is lowest for the most negative bias, so it is a reference metric only."""


class Objective(BaseModel):
    model_config = _SCHEMA

    metric: str = "wape"
    horizon_weights: dict[str, float]

    @field_validator("metric")
    @classmethod
    def _falls_as_error_falls(cls, metric: str) -> str:
        if metric not in OBJECTIVE_METRICS:
            raise ValueError(
                f"{metric!r} is not one of {list(OBJECTIVE_METRICS)}, the metrics "
                "that fall as forecast error falls; a signed metric may be a "
                "reference metric."
            )
        return metric

    @field_validator("horizon_weights")
    @classmethod
    def _weights_are_positive(cls, weights: dict[str, float]) -> dict[str, float]:
        if not weights:
            raise ValueError("is empty; weight at least one horizon.")
        refused = {
            key: weight
            for key, weight in weights.items()
            if not (math.isfinite(weight) and weight > 0)
        }
        if refused:
            raise ValueError(f"{refused} must be finite and above zero.")
        # Normalizing by an infinite total turns every weight into 0.0.
        if not math.isfinite(sum(weights.values())):
            raise ValueError(f"{weights} sum past the largest float; scale them down.")
        return weights


class TpeSamplerSettings(BaseModel):
    """Every TPE setting whose default differs between Optuna versions is required."""

    model_config = _SCHEMA

    name: Literal["tpe"]
    seed: int = Field(ge=0, le=_MAX_SEED)
    constant_liar: bool
    multivariate: bool
    n_startup_trials: int = Field(ge=0)


class RandomSamplerSettings(BaseModel):
    model_config = _SCHEMA

    name: Literal["random"]
    seed: int = Field(ge=0, le=_MAX_SEED)


class GridSamplerSettings(BaseModel):
    model_config = _SCHEMA

    name: Literal["grid"]
    seed: int = Field(ge=0, le=_MAX_SEED)
    grid: dict[str, list[float | int]]


class StudySearch(BaseModel):
    """What a search samples, how, and for how many trials."""

    model_config = _SCHEMA

    space: dict[str, Annotated[FloatRange | IntRange, Field(discriminator="type")]]
    sampler: Annotated[
        TpeSamplerSettings | RandomSamplerSettings | GridSamplerSettings,
        Field(discriminator="name"),
    ]
    pruner: Literal["wilcoxon", "median", "none"] = "wilcoxon"
    n_trials: int = Field(default=100, gt=0)

    @model_validator(mode="after")
    def _unsearchable_names_are_not_searched(self) -> "StudySearch":
        for name, reason in _UNSEARCHABLE.items():
            if name in self.space:
                raise ValueError(f"search.space.{name} is searched; {reason}.")
        return self

    @model_validator(mode="after")
    def _grid_matches_the_search_space(self) -> "StudySearch":
        """Optuna only warns on an out-of-range grid value, and runs it."""
        if not isinstance(self.sampler, GridSamplerSettings):
            return self
        grid = self.sampler.grid
        if set(grid) != set(self.space):
            raise ValueError(
                f"search.sampler.grid names {sorted(grid)} and search.space names "
                f"{sorted(self.space)}; they must match."
            )
        for name, values in grid.items():
            space = self.space[name]
            if not values:
                raise ValueError(f"search.sampler.grid.{name} is empty.")
            if len(set(values)) != len(values):
                raise ValueError(
                    f"search.sampler.grid.{name} {values} repeats a value."
                )
            if isinstance(space, IntRange) and any(
                isinstance(value, float) for value in values
            ):
                raise ValueError(
                    f"search.sampler.grid.{name} {values} holds a float, and "
                    f"search.space.{name} is an int range."
                )
            outside = [
                value for value in values if not space.low <= value <= space.high
            ]
            if outside:
                raise ValueError(
                    f"search.sampler.grid.{name} holds {outside}, outside "
                    f"search.space.{name}'s [{space.low}, {space.high}]."
                )
        return self


BLOCKS: tuple[str, ...] = ("model", "benchmark")
"""The study config's model blocks; every loop over them reads this tuple."""

# Which file may write each key; inputs' entries are named by dotted path.
GROUP_PROTOCOL_KEYS: tuple[str, ...] = (
    "inputs.panel",
    "inputs.calendar",
    "data",
    "tiering",
    "weighting",
    "cross_validation",
    "evaluation",
    "aggregation",
    "validation_periods",
    "test_periods",
    "objective",
    "reference_metrics",
    "benchmark",
    "storage",
)
STUDY_FILE_KEYS: tuple[str, ...] = (
    "group_protocol",
    "inputs.additional_exog",
    "model",
    "search",
    "fold_artifacts",
)


def _hyperparameter_places(
    config: "StudyConfig", block: str
) -> dict[str, Mapping[str, Any]]:
    """Where a block writes its hyperparameters, keyed by field; only the model
    searches."""
    settings: StudyModel = getattr(config, block)
    places: dict[str, Mapping[str, Any]] = {
        f"{block}.features": settings.features.arguments,
        f"{block}.fixed_hyperparameters": settings.fixed_hyperparameters,
    }
    if block == "model" and config.search is not None:
        places["search.space"] = config.search.space
    return places


class StudyConfig(BaseModel):
    """A study file merged with the group protocol it names: everything that defines a
    study."""

    model_config = _SCHEMA

    group_protocol: str
    inputs: StudyInputs
    # Train's blocks; the backtest's are validated when composed.
    data: dict[str, Any]
    tiering: Tiering
    weighting: Weighting
    cross_validation: dict[str, Any]
    evaluation: dict[str, Any]
    aggregation: dict[str, Any]
    model: StudyModel
    benchmark: StudyModel
    search: StudySearch | None = None
    validation_periods: EvaluationPeriods
    test_periods: EvaluationPeriods | None = None
    objective: Objective
    reference_metrics: list[str] = ["wrmae_pooled", "signed_bias_pooled"]
    fold_artifacts: Literal["none", "last", "last_per_month", "all"] | list[date] = (
        "last_per_month"
    )
    storage: StorageSettings

    @field_validator("reference_metrics")
    @classmethod
    def _are_registry_metrics_named_once(cls, names: list[str]) -> list[str]:
        unknown = [name for name in names if name not in METRIC_NAMES]
        if unknown:
            raise ValueError(f"{unknown} are not among {list(METRIC_NAMES)}.")
        if len(set(names)) != len(names):
            raise ValueError(f"{names} repeats a metric; name each once.")
        return names

    @field_validator("fold_artifacts")
    @classmethod
    def _explicit_dates_are_increasing(
        cls, selection: str | list[date]
    ) -> str | list[date]:
        if isinstance(selection, list):
            if not selection:
                raise ValueError("is an empty list; name a date, or write none.")
            if any(
                later <= earlier for earlier, later in itertools.pairwise(selection)
            ):
                days = [day.isoformat() for day in selection]
                raise ValueError(f"{days} is not strictly increasing.")
        return selection

    @model_validator(mode="after")
    def _each_name_in_one_place(self) -> "StudyConfig":
        for block in BLOCKS:
            places = _hyperparameter_places(self, block)
            for place, names in places.items():
                # tsbricks replaces a configured future_x_df with the exogenous
                # frame whenever there is one (runner/model_invocation.py).
                if "future_x_df" in names:
                    raise ValueError(
                        f"{place} names future_x_df, the exogenous frame tsbricks "
                        "passes in place of any written value; remove it."
                    )
            for first, second in itertools.combinations(places, 2):
                shared = sorted(set(places[first]) & set(places[second]))
                if shared:
                    raise ValueError(
                        f"{first} and {second} both name {shared}; name each once."
                    )
        return self

    @model_validator(mode="after")
    def _benchmark_saves_nothing(self) -> "StudyConfig":
        if self.benchmark.save_callable is not None:
            raise ValueError(
                "benchmark.save_callable is set, and a benchmark's models are never "
                "saved; remove it."
            )
        return self

    @model_validator(mode="after")
    def _roles_have_distinct_names(self) -> "StudyConfig":
        """Evaluate refuses one name in both roles only once the benchmark is scored,
        which may be the first record call."""
        if self.benchmark.name == self.model.name:
            raise ValueError(
                f"benchmark.name and model.name are both {self.model.name!r}, which "
                "would label two forecasts as one; compare a model with itself under "
                "two names."
            )
        return self

    @model_validator(mode="after")
    def _windows_are_ordered_and_aligned(self) -> "StudyConfig":
        """Derived months are known only once the panel is read, so the order is
        checked here only when both windows list theirs."""
        validation = _listed_months("validation_periods", self.validation_periods)
        if self.test_periods is None:
            return self
        test = _listed_months("test_periods", self.test_periods)
        horizon = self.validation_periods.forecast_horizon_months
        if self.test_periods.forecast_horizon_months != horizon:
            raise ValueError(
                f"test_periods.forecast_horizon_months is "
                f"{self.test_periods.forecast_horizon_months}, and validation's is "
                f"{horizon}; one objective scores one set of horizons."
            )
        if validation is not None and test is not None and test[0] <= validation[-1]:
            raise ValueError(
                f"test_periods.start_months begins at {test[0]}, not after "
                f"validation's last start month, {validation[-1]}."
            )
        return self

    @model_validator(mode="after")
    def _horizon_weights_name_scored_horizons(self) -> "StudyConfig":
        horizons = self.validation_periods.forecast_horizon_months
        allowed = {f"horizon_{h}" for h in range(1, horizons + 1)}
        unknown = sorted(set(self.objective.horizon_weights) - allowed)
        if unknown:
            raise ValueError(
                f"objective.horizon_weights names {unknown}; the windows score "
                f"{sorted(allowed)}."
            )
        return self

    @model_validator(mode="after")
    def _reference_metrics_leave_out_the_objective(self) -> "StudyConfig":
        """Evaluate refuses a metric named twice, so the overlap is refused at load."""
        metric = self.objective.metric
        if metric not in self.reference_metrics:
            return self
        if "reference_metrics" in self.model_fields_set:
            raise ValueError(
                f"reference_metrics names objective.metric {metric!r}, which is "
                "scored already; remove it from reference_metrics."
            )
        raise ValueError(
            f"objective.metric {metric!r} is among the default reference_metrics "
            f"{self.reference_metrics}; list reference_metrics without it."
        )


def _is_numeric_text(value: Any) -> bool:
    """Text Python reads as a number, ``inf`` included, which YAML spells ``.inf``."""
    if not isinstance(value, str):
        return False
    try:
        float(value)
    except ValueError:
        return False
    return True


def _numeric_text_error(path: str, text: str) -> ValueError:
    """The refusal, then the fix if a number was meant: unquote a quoted number, or
    respell text YAML's float rule left as text."""
    refusal = (
        f"{path} is the text {text!r}, which looks like a number, and numeric-looking "
        "text is refused anywhere in the file."
    )
    if not isinstance(yaml.safe_load(text), str):
        return ValueError(f"{refusal} If a number was meant, drop the quotes.")
    number = float(text)
    # An integer's float spelling would fail an int field.
    spelling = (
        str(int(number))
        if number.is_integer()
        else SafeRepresenter().represent_float(number).value
    )
    return ValueError(
        f"{refusal} If a number was meant, write {spelling}, since YAML reads a float "
        "only with a dot and a signed exponent."
    )


def _refuse_numeric_text(value: Any, path: str) -> None:
    """Refuse numeric text anywhere in the parsed file, ``Any`` fields included."""
    if isinstance(value, dict):
        for key, item in value.items():
            _refuse_numeric_text(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _refuse_numeric_text(item, f"{path}[{index}]")
    elif _is_numeric_text(value):
        raise _numeric_text_error(path, value)


def _check_the_endpoint(
    config: StudyConfig, block: str, field: str, dotted_path: str, endpoint: Any
) -> None:
    """The endpoint must be strict, and an unwritten n_jobs must default to 1."""
    parameters = inspect.signature(endpoint).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        raise ValueError(
            f"{field} {dotted_path!r} takes **kwargs, which would swallow a misspelled "
            "hyperparameter: declare the fit callable, or make the callable strict."
        )
    settings: StudyModel = getattr(config, block)
    written = {*settings.features.arguments, *settings.fixed_hyperparameters}
    # A written value is recorded; only the signature's default is silent.
    if "n_jobs" in parameters and "n_jobs" not in written:
        default = parameters["n_jobs"].default
        if default != 1:
            raise ValueError(
                f"{field} {dotted_path!r} would run n_jobs={default!r} by default; set "
                f"{block}.fixed_hyperparameters.n_jobs so the study records it."
            )


def _check_callables(config: StudyConfig) -> None:
    """Check each block's endpoint: its fit when declared, else its fit-and-predict
    callable. A declared fit must be what its wrapper's module binds to the fit's
    name, so the endpoint checked is the one the wrapper calls."""
    for block in BLOCKS:
        settings: StudyModel = getattr(config, block)
        wrapper = dynamic_import(settings.fit_predict_callable)
        field, path, endpoint = (
            f"{block}.fit_predict_callable",
            settings.fit_predict_callable,
            wrapper,
        )
        if settings.fit_callable is not None:
            field, path = f"{block}.fit_callable", settings.fit_callable
            endpoint = dynamic_import(path)
            module = sys.modules[wrapper.__module__]
            if getattr(module, endpoint.__name__, None) is not endpoint:
                raise ValueError(
                    f"The module of {block}.fit_predict_callable "
                    f"{settings.fit_predict_callable!r} does not bind "
                    f"{endpoint.__name__!r} to {field} {path!r}, so the study would "
                    "check one fit while its trials run another."
                )
        _check_the_endpoint(config, block, field, path, endpoint)


def resolve_study(config: StudyConfig) -> dict[str, Any]:
    """Resolve a study: what it runs, as ``config/resolved_study.json`` records it.

    ``search.n_trials`` is left out, so a study is extended by raising it. Horizon
    weights are normalized to sum to 1.

    Args:
        config: The validated study.

    Returns:
        dict[str, Any]: JSON-serializable: ``study``, the study with its defaults, and
            ``objective``, the normalized horizon weights and the averaging rule.
    """
    weights = config.objective.horizon_weights
    total = sum(weights.values())
    return {
        "study": config.model_dump(mode="json", exclude={"search": {"n_trials"}}),
        "objective": {
            "horizon_weights": {key: weight / total for key, weight in weights.items()},
            "averaging": "each_origin_once",
        },
    }


def _anchored(location: Any, folder: Path) -> Any:
    """A relative local path resolved against ``folder``; anything else as written."""
    if (
        not isinstance(location, str)
        or _URL_SCHEME.match(location)
        or Path(location).is_absolute()
    ):
        return location
    return str((folder / location).resolve())


def _require_its_own_keys(
    path: Path, data: dict[str, Any], allowed: tuple[str, ...]
) -> None:
    """Refuse a key the file's tuple lacks, whether the other file's or neither's."""
    written = [key for key in data if key != "inputs"]
    written += [f"inputs.{name}" for name in data.get("inputs", {})]
    misplaced = [key for key in written if key not in allowed]
    if misplaced:
        raise ValueError(
            f"{path} holds {misplaced}; this file may hold only {list(allowed)}."
        )


def load_study_config(path: Path) -> StudyConfig:
    """Load a study file and the group protocol it names, merge and validate them
    strictly, and check the code they name.

    A relative local path resolves from the folder of the file naming it.

    Args:
        path: The study file.

    Raises:
        KeyError: If the study file names no ``group_protocol``.
        ValueError: If a file repeats a key, is empty or is not a mapping; if a file
            holds a key that belongs in the other file or in neither; if a value is
            text that parses as a number; if an endpoint takes ``**kwargs`` or
            defaults an unwritten ``n_jobs`` to other than 1; or if a wrapper's
            module does not bind its declared fit.
        ValidationError: If the merged files do not satisfy ``StudyConfig``.
        ModuleNotFoundError: If a fit-and-predict or fit callable's module is
            missing; ``AttributeError`` if the module lacks the callable.

    Returns:
        StudyConfig: The validated study.
    """
    # Train's loader: yaml.safe_load keeps the last of a repeated key, silently.
    study = _load_config_file(path)
    _refuse_numeric_text(study, "")
    study["group_protocol"] = _anchored(study["group_protocol"], path.parent)
    protocol_path = Path(study["group_protocol"])
    protocol = _load_config_file(protocol_path)
    _refuse_numeric_text(protocol, "")
    _require_its_own_keys(path, study, STUDY_FILE_KEYS)
    _require_its_own_keys(protocol_path, protocol, GROUP_PROTOCOL_KEYS)
    inputs = {
        name: _anchored(location, file.parent)
        for data, file in ((protocol, protocol_path), (study, path))
        for name, location in data.get("inputs", {}).items()
    }
    data = {**protocol, **study, "inputs": inputs}
    config = StudyConfig.model_validate(data, strict=True)
    _check_callables(config)
    return config

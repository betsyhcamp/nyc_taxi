import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from modeldev.resolved_study import differing_keys, resolve_study
from modeldev.study_config import StudyConfig

LoadVariant = Callable[[dict[str, Any]], StudyConfig]
LoadText = Callable[[str], StudyConfig]


def _respelled(text: str, old: str, new: str) -> str:
    """``text`` with its one ``old`` replaced; a missing ``old`` would pass as equal."""
    assert text.count(old) == 1
    return text.replace(old, new)


def _set_in_layer(path: Path, dotted: str, value: Any) -> None:
    """Set one dotted key in a Train layer file."""
    data = yaml.safe_load(path.read_text())
    *parents, leaf = dotted.split(".")
    node = data
    for key in parents:
        node = node[key]
    assert leaf in node
    node[leaf] = value
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def test_the_study_content_holds_every_field_but_n_trials(
    load_variant: LoadVariant, config_dir: Path
) -> None:
    """A field missing from the content would change without changing the hash."""
    content = resolve_study(load_variant({}), config_dir).content

    assert set(content["study"]) == set(StudyConfig.model_fields) - {"n_trials"}


def test_the_hash_ignores_comments(
    study_config_yaml: str, load_study_text: LoadText, config_dir: Path
) -> None:
    """A comment edit must not refuse a resume."""
    commented = "# A note on this study.\n" + _respelled(
        study_config_yaml, "pruner: wilcoxon", "pruner: wilcoxon  # the default"
    )

    assert (
        resolve_study(load_study_text(commented), config_dir).config_hash
        == resolve_study(load_study_text(study_config_yaml), config_dir).config_hash
    )


def test_the_hash_ignores_number_spelling(
    study_config_yaml: str, load_study_text: LoadText, config_dir: Path
) -> None:
    """Two spellings of one float are one study."""
    hashes = {
        resolve_study(
            load_study_text(
                _respelled(study_config_yaml, "low: 0.001", f"low: {text}")
            ),
            config_dir,
        ).config_hash
        for text in ("1.0e-8", "0.00000001")
    }

    assert len(hashes) == 1


def test_the_hash_ignores_n_trials(load_variant: LoadVariant, config_dir: Path) -> None:
    """Extending a study raises n_trials, and must still resume."""
    assert (
        resolve_study(load_variant({"n_trials": 50}), config_dir).config_hash
        == resolve_study(load_variant({}), config_dir).config_hash
    )


def test_the_hash_ignores_key_order_in_a_train_layer(
    load_variant: LoadVariant, config_dir: Path
) -> None:
    """Reordering backtest.yaml changes nothing Train reads."""
    config = load_variant({})
    before = resolve_study(config, config_dir).config_hash
    backtest = config_dir / "train" / "backtest.yaml"
    original = yaml.safe_load(backtest.read_text())
    reordered = dict(reversed(original.items()))
    backtest.write_text(yaml.safe_dump(reordered, sort_keys=False))

    assert list(yaml.safe_load(backtest.read_text())) != list(original)
    assert resolve_study(config, config_dir).config_hash == before


@pytest.mark.parametrize(
    ("edits", "path"),
    [
        ({"pruner": "median"}, "study.pruner"),
        (
            {"model.fixed_hyperparameters.freq": "W-MON"},
            "study.model.fixed_hyperparameters.freq",
        ),
        ({"model.features.lags": [1, 26]}, "study.model.features.lags"),
    ],
    ids=["pruner", "fixed_hyperparameter", "feature_argument"],
)
def test_the_hash_changes_with_a_study_field(
    load_variant: LoadVariant, config_dir: Path, edits: dict[str, Any], path: str
) -> None:
    """Any edit to what a study runs refuses its resume, naming what changed."""
    stored = resolve_study(load_variant({}), config_dir)
    current = resolve_study(load_variant(edits), config_dir)

    assert current.config_hash != stored.config_hash
    assert differing_keys(stored.content, current.content) == [path]


@pytest.mark.parametrize(
    ("dotted", "edits"),
    [
        ("model.features.lags", {}),
        (
            "model.fixed_hyperparameters.alpha",
            {"search_space": {"depth": {"type": "int", "low": 1, "high": 8}}},
        ),
    ],
    ids=["feature_argument", "fixed_hyperparameter"],
)
def test_the_hash_tells_infinity_from_null(
    load_variant: LoadVariant, config_dir: Path, dotted: str, edits: dict[str, Any]
) -> None:
    """JSON dumps both as null by default, which would let one resume as the other."""
    hashes = {
        resolve_study(load_variant(edits | {dotted: value}), config_dir).config_hash
        for value in (float("inf"), None)
    }

    assert len(hashes) == 2


@pytest.mark.parametrize(
    ("layer", "dotted", "value"),
    [
        ("base/data.yaml", "data.freq", "W-MON"),
        ("train/backtest.yaml", "aggregation.agg_func", "mean"),
        ("train/modeling.yaml", "tiering.trailing_weeks", 26),
        ("train/modeling.yaml", "weighting.dampening", "sqrt"),
    ],
    ids=["data", "backtest", "tiering", "weighting"],
)
def test_the_hash_changes_with_each_train_layer(
    load_variant: LoadVariant, config_dir: Path, layer: str, dotted: str, value: Any
) -> None:
    """An edit to Train's settings mid-study would otherwise resume unnoticed."""
    config = load_variant({})
    before = resolve_study(config, config_dir).config_hash
    _set_in_layer(config_dir / layer, dotted, value)

    assert resolve_study(config, config_dir).config_hash != before


def test_horizon_weights_are_normalized(
    load_variant: LoadVariant, config_dir: Path
) -> None:
    """The weights the objective uses sum to 1, whatever scale the file writes."""
    config = load_variant(
        {"objective.horizon_weights": {"horizon_1": 2.0, "horizon_2": 1.0}}
    )

    weights = resolve_study(config, config_dir).content["objective"]["horizon_weights"]

    assert weights == pytest.approx({"horizon_1": 2 / 3, "horizon_2": 1 / 3})


def test_differing_keys_names_a_changed_nested_key_by_its_dotted_path(
    load_variant: LoadVariant, config_dir: Path
) -> None:
    """The resume refusal must say which setting moved, not that the study did."""
    stored = resolve_study(load_variant({}), config_dir).content
    current = resolve_study(
        load_variant({"search_space.alpha.high": 0.5}), config_dir
    ).content

    assert differing_keys(stored, current) == ["study.search_space.alpha.high"]


def test_differing_keys_names_a_key_present_on_one_side_only(
    load_variant: LoadVariant, config_dir: Path
) -> None:
    """A schema upgrade adds a field, which the refusal must name."""
    current = resolve_study(load_variant({}), config_dir).content
    stored = copy.deepcopy(current)
    del stored["study"]["pruner"]

    assert differing_keys(stored, current) == ["study.pruner"]


def test_differing_keys_are_sorted(load_variant: LoadVariant, config_dir: Path) -> None:
    """Six paths, so traversal order is unlikely to be sorted by chance."""
    stored = resolve_study(load_variant({}), config_dir).content
    current = resolve_study(
        load_variant(
            {
                "pruner": "median",
                "fold_artifacts": "all",
                "sampler.seed": 1,
                "search_space.depth.high": 6,
                "model.name": "stand_in_b",
                "inputs.panel": "data/panel.parquet",
            }
        ),
        config_dir,
    ).content

    paths = differing_keys(stored, current)

    assert len(paths) == 6
    assert paths == sorted(paths)


def test_differing_keys_returns_nothing_for_equal_contents(
    load_variant: LoadVariant, config_dir: Path
) -> None:
    """An unchanged study resumes."""
    content = resolve_study(load_variant({}), config_dir).content

    assert differing_keys(content, copy.deepcopy(content)) == []

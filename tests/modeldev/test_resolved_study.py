import copy
from collections.abc import Callable
from typing import Any

import pytest
import yaml

from modeldev.resolved_study import differing_keys, resolve_study
from modeldev.study_config import StudyConfig, StudySearch

LoadVariant = Callable[[dict[str, Any]], StudyConfig]
LoadText = Callable[[str], StudyConfig]


def _respelled(text: str, old: str, new: str) -> str:
    """``text`` with its one ``old`` replaced; a missing ``old`` would pass as equal."""
    assert text.count(old) == 1
    return text.replace(old, new)


def test_the_study_content_holds_every_field_but_n_trials(
    load_variant: LoadVariant,
) -> None:
    """A field missing from the content would change without changing the hash."""
    content = resolve_study(load_variant({})).content

    assert set(content["study"]) == set(StudyConfig.model_fields)
    assert set(content["study"]["search"]) == set(StudySearch.model_fields) - {
        "n_trials"
    }


def test_the_hash_ignores_comments(
    study_file_yaml: str, load_study_text: LoadText
) -> None:
    """A comment edit must not refuse a resume."""
    commented = "# A note on this study.\n" + _respelled(
        study_file_yaml, "pruner: wilcoxon", "pruner: wilcoxon  # the default"
    )

    assert (
        resolve_study(load_study_text(commented)).config_hash
        == resolve_study(load_study_text(study_file_yaml)).config_hash
    )


def test_the_hash_ignores_number_spelling(
    study_file_yaml: str, load_study_text: LoadText
) -> None:
    """Two spellings of one float are one study."""
    hashes = {
        resolve_study(
            load_study_text(_respelled(study_file_yaml, "low: 0.001", f"low: {text}"))
        ).config_hash
        for text in ("1.0e-8", "0.00000001")
    }

    assert len(hashes) == 1


def test_the_hash_ignores_n_trials(load_variant: LoadVariant) -> None:
    """Extending a study raises n_trials, and must still resume."""
    assert (
        resolve_study(load_variant({"search.n_trials": 50})).config_hash
        == resolve_study(load_variant({})).config_hash
    )


def test_the_hash_ignores_key_order_in_a_protocol_block(
    load_variant: LoadVariant, group_protocol_yaml: str
) -> None:
    """Reordering the evaluation block changes nothing Train reads."""
    original = yaml.safe_load(group_protocol_yaml)["evaluation"]
    reordered = dict(reversed(original.items()))

    assert list(reordered) != list(original)
    assert (
        resolve_study(load_variant({"evaluation": reordered})).config_hash
        == resolve_study(load_variant({})).config_hash
    )


@pytest.mark.parametrize(
    ("edits", "path"),
    [
        ({"search.pruner": "median"}, "study.search.pruner"),
        (
            {"model.fixed_hyperparameters.freq": "W-MON"},
            "study.model.fixed_hyperparameters.freq",
        ),
        ({"model.features.lags": [1, 26]}, "study.model.features.lags"),
        ({"data.freq": "W-MON"}, "study.data.freq"),
        ({"tiering.trailing_weeks": 26}, "study.tiering.trailing_weeks"),
        ({"weighting.dampening": "sqrt"}, "study.weighting.dampening"),
        ({"cross_validation.mode": "rolling"}, "study.cross_validation.mode"),
        (
            {"evaluation.native.metrics.definitions": []},
            "study.evaluation.native.metrics.definitions",
        ),
        ({"aggregation.agg_func": "mean"}, "study.aggregation.agg_func"),
        ({"storage.bucket_name": "other"}, "study.storage.bucket_name"),
    ],
    ids=[
        "pruner",
        "fixed_hyperparameter",
        "feature_argument",
        "data",
        "tiering",
        "weighting",
        "cross_validation",
        "evaluation",
        "aggregation",
        "storage",
    ],
)
def test_the_hash_changes_with_a_study_field(
    load_variant: LoadVariant, edits: dict[str, Any], path: str
) -> None:
    """Any edit to what a study runs refuses its resume, naming what changed."""
    stored = resolve_study(load_variant({}))
    current = resolve_study(load_variant(edits))

    assert current.config_hash != stored.config_hash
    assert differing_keys(stored.content, current.content) == [path]


@pytest.mark.parametrize(
    ("dotted", "edits"),
    [
        ("model.features.lags", {}),
        (
            "model.fixed_hyperparameters.alpha",
            {"search.space": {"depth": {"type": "int", "low": 1, "high": 8}}},
        ),
    ],
    ids=["feature_argument", "fixed_hyperparameter"],
)
def test_the_hash_tells_infinity_from_null(
    load_variant: LoadVariant, dotted: str, edits: dict[str, Any]
) -> None:
    """JSON dumps both as null by default, which would let one resume as the other."""
    hashes = {
        resolve_study(load_variant(edits | {dotted: value})).config_hash
        for value in (float("inf"), None)
    }

    assert len(hashes) == 2


def test_horizon_weights_are_normalized(load_variant: LoadVariant) -> None:
    """The weights the objective uses sum to 1, whatever scale the file writes."""
    config = load_variant(
        {"objective.horizon_weights": {"horizon_1": 2.0, "horizon_2": 1.0}}
    )

    weights = resolve_study(config).content["objective"]["horizon_weights"]

    assert weights == pytest.approx({"horizon_1": 2 / 3, "horizon_2": 1 / 3})


def test_differing_keys_names_a_changed_nested_key_by_its_dotted_path(
    load_variant: LoadVariant,
) -> None:
    """The resume refusal must say which setting moved, not that the study did."""
    stored = resolve_study(load_variant({})).content
    current = resolve_study(load_variant({"search.space.alpha.high": 0.5})).content

    assert differing_keys(stored, current) == ["study.search.space.alpha.high"]


def test_differing_keys_names_a_key_present_on_one_side_only(
    load_variant: LoadVariant,
) -> None:
    """A schema upgrade adds a field, which the refusal must name."""
    current = resolve_study(load_variant({})).content
    stored = copy.deepcopy(current)
    del stored["study"]["search"]["pruner"]

    assert differing_keys(stored, current) == ["study.search.pruner"]


def test_differing_keys_are_sorted(load_variant: LoadVariant) -> None:
    """Six paths, so traversal order is unlikely to be sorted by chance."""
    stored = resolve_study(load_variant({})).content
    current = resolve_study(
        load_variant(
            {
                "search.pruner": "median",
                "fold_artifacts": "all",
                "search.sampler.seed": 1,
                "search.space.depth.high": 6,
                "model.name": "stand_in_b",
                "inputs.panel": "data/panel.parquet",
            }
        )
    ).content

    paths = differing_keys(stored, current)

    assert len(paths) == 6
    assert paths == sorted(paths)


def test_differing_keys_returns_nothing_for_equal_contents(
    load_variant: LoadVariant,
) -> None:
    """An unchanged study resumes."""
    content = resolve_study(load_variant({})).content

    assert differing_keys(content, copy.deepcopy(content)) == []

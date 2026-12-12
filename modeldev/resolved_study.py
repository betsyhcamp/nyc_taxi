"""A study resolved for running, and its hash."""

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from modeldev.study_config import StudyConfig


@dataclass(frozen=True)
class ResolvedStudy:
    """What a study runs, and its hash. ``content`` is JSON-serializable."""

    content: dict[str, Any]
    config_hash: str


def canonical_json(content: Any) -> str:
    """``content`` as compact JSON with sorted keys, which tells ``NaN`` from null.

    Args:
        content: A JSON-serializable value.

    Returns:
        str: The text the hash is taken of.
    """
    return json.dumps(content, sort_keys=True, separators=(",", ":"))


def study_content(config: StudyConfig) -> dict[str, Any]:
    """The study part of a resolved study's content.

    Args:
        config: The validated study.

    Returns:
        dict[str, Any]: The study with its defaults, less ``search.n_trials``.
    """
    return config.model_dump(mode="json", exclude={"search": {"n_trials"}})


def study_config_hash(content: dict[str, Any]) -> str:
    """The ``sha256:<hex>`` of ``content`` as canonical JSON, keys sorted.

    Args:
        content: A resolved study's content.

    Returns:
        str: The prefixed hash, the form Train uses for config-file hashes.
    """
    return f"sha256:{sha256(canonical_json(content).encode()).hexdigest()}"


def resolve_study(config: StudyConfig) -> ResolvedStudy:
    """Resolve a study and hash it.

    ``search.n_trials`` is left out, so a study can be extended without changing its
    hash. Horizon weights are normalized to sum to 1.

    Args:
        config: The validated study.

    Returns:
        ResolvedStudy: The resolved content and its hash.
    """
    weights = config.objective.horizon_weights
    total = sum(weights.values())
    content = {
        "study": study_content(config),
        "objective": {
            "horizon_weights": {key: weight / total for key, weight in weights.items()},
            "averaging": "each_origin_once",
        },
    }
    return ResolvedStudy(content=content, config_hash=study_config_hash(content))


def _differing_paths(stored: Any, current: Any, path: str) -> list[str]:
    """Dotted paths below ``path`` whose values differ, descending through mappings."""
    if not (isinstance(stored, dict) and isinstance(current, dict)):
        return [] if stored == current else [path]
    paths = []
    for key in stored.keys() | current.keys():
        child = f"{path}.{key}" if path else str(key)
        if key not in stored or key not in current:
            paths.append(child)
        else:
            paths.extend(_differing_paths(stored[key], current[key], child))
    return paths


def differing_keys(stored: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """The dotted paths whose values differ between two resolved contents.

    Args:
        stored: The content a study started with.
        current: The content rebuilt on resume.

    Returns:
        list[str]: Sorted paths, a key present on one side only included.
    """
    return sorted(_differing_paths(stored, current, ""))

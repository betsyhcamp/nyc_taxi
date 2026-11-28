"""A study resolved with the Train settings it reads, and its hash."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, cast

from fcstnyctaxi.lib.config.bindings import train_modeling_bindings
from fcstnyctaxi.lib.config.composition import compose_config
from fcstnyctaxi.lib.config.loading import _load_config_file
from fcstnyctaxi.schemas.config.train import TrainModelingConfig
from modeldev.study_config import StudyConfig

# Relative to config_dir, as in fcstnyctaxi/lib/config/bindings.py; a move there
# raises FileNotFoundError here.
_DATA_FRAGMENT = Path("base/data.yaml")
_BACKTEST_FRAGMENT = Path("train/backtest.yaml")


@dataclass(frozen=True)
class ResolvedStudy:
    """What a study runs, and its hash. ``content`` is JSON-serializable."""

    content: dict[str, Any]
    config_hash: str


def study_config_hash(content: dict[str, Any]) -> str:
    """The ``sha256:<hex>`` of ``content`` as canonical JSON, keys sorted.

    Args:
        content: A resolved study's content.

    Returns:
        str: The prefixed hash, the form Train uses for config-file hashes.
    """
    canonical = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return f"sha256:{sha256(canonical.encode()).hexdigest()}"


def resolve_study(config: StudyConfig, config_dir: Path) -> ResolvedStudy:
    """Resolve a study with the Train settings it reads, and hash it.

    ``n_trials`` is left out, so a study can be extended without changing its hash.
    Horizon weights are normalized to sum to 1.

    Args:
        config: The validated study config file.
        config_dir: Train's config tree, holding ``base/`` and ``train/``.

    Raises:
        FileNotFoundError: If a Train layer does not exist.

    Returns:
        ResolvedStudy: The resolved content and its hash.
    """
    weights = config.objective.horizon_weights
    total = sum(weights.values())
    modeling = cast(
        TrainModelingConfig,
        compose_config(config_dir, train_modeling_bindings()).config,
    )
    content = {
        "study": config.model_dump(mode="json", exclude={"n_trials"}),
        "objective": {
            "horizon_weights": {key: weight / total for key, weight in weights.items()},
            "averaging": "each_origin_once",
        },
        "train_layers": {
            "data": _load_config_file(config_dir / _DATA_FRAGMENT)["data"],
            "backtest": _load_config_file(config_dir / _BACKTEST_FRAGMENT),
            "tiering": modeling.tiering.model_dump(mode="json"),
            "weighting": modeling.weighting.model_dump(mode="json"),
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

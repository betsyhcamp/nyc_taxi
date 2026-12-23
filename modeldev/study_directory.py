"""Everything a study writes once: its config, code and inputs."""

import hashlib
import importlib
import inspect
import io
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import fsspec
import pandas as pd

from modeldev._train import get_project_root_dir, mint_run_id, require_git_hash
from modeldev.evaluation import PreparedStudy
from modeldev.resolved_study import ResolvedStudy
from modeldev.study_config import StudyConfig

STUDIES_FOLDER = Path("local_outputs/dev/modeldev")
"""Where studies are written, under the repo root."""

_DEPENDENCY_FILES = ("pyproject.toml", "uv.lock", ".python-version")
# Train's snapshot names, as backtest_impl writes them.
_SNAPSHOTS = {
    "panel": "time_series_snapshot.parquet",
    "calendar": "fiscal_calendar.parquet",
    "additional_exog": "additional_exog.parquet",
}


def _write_code(code: Path, root: Path, config: StudyConfig) -> None:
    """The commit, the uncommitted diff, the modules of the callables a study runs and
    the dependency files; git ignores untracked files, so the module copies record
    them. No benchmark model is saved, so its save callable is left out."""
    code.mkdir()
    git_hash = require_git_hash(root)
    (code / "git_hash.txt").write_text(f"{git_hash}\n")
    if git_hash.endswith("-dirty"):
        diff = subprocess.run(
            ["git", "diff", "HEAD"], cwd=root, capture_output=True, check=True
        )
        (code / "diff.patch").write_bytes(diff.stdout)
    paths = (
        config.model.fit_predict_callable,
        config.model.fit_callable,
        config.model.save_callable,
        config.benchmark.fit_predict_callable,
        config.benchmark.fit_callable,
    )
    modules = {path.rsplit(".", 1)[0] for path in paths if path is not None}
    # Named by dotted module, since two packages may hold one file name.
    for module in sorted(modules):
        source = inspect.getsourcefile(importlib.import_module(module))
        shutil.copyfile(source, code / f"{module}.py")
    for name in _DEPENDENCY_FILES:
        shutil.copyfile(root / name, code / name)


def create_study_directory(
    study_file: Path, config: StudyConfig, resolved: ResolvedStudy
) -> Path:
    """Make a new study's folder, and record its config and code there.

    Args:
        study_file: The study file the config was loaded from.
        config: The validated study.
        resolved: ``resolve_study`` of ``config``.

    Raises:
        RuntimeError: If git cannot give the repo root's commit.

    Returns:
        Path: The study folder, ``local_outputs/dev/modeldev/<study_id>/``.
    """
    root = get_project_root_dir()
    study_dir = root / STUDIES_FOLDER / mint_run_id("modeldev")
    study_dir.mkdir(parents=True, exist_ok=False)
    config_dir = study_dir / "config"
    config_dir.mkdir()
    shutil.copyfile(study_file, config_dir / "study.yaml")
    shutil.copyfile(config.group_protocol, config_dir / "group_protocol.yaml")
    resolved_json = {"config_hash": resolved.config_hash, "content": resolved.content}
    (config_dir / "resolved_study.json").write_text(
        json.dumps(resolved_json, sort_keys=True, indent=2) + "\n"
    )
    _write_code(study_dir / "code", root, config)
    return study_dir


def read_inputs(
    config: StudyConfig,
) -> tuple[dict[str, pd.DataFrame | None], dict[str, Any]]:
    """Read each declared input once, hashing the bytes that are then parsed.

    Writes nothing, so a notebook can load a study's inputs without a study folder.

    Args:
        config: The validated study.

    Returns:
        tuple[dict[str, pd.DataFrame | None], dict[str, Any]]: The frames, keyed by
            ``prepare_study``'s parameter names, ``additional_exog`` None when
            undeclared; and the sources, each input's location and ``sha256``, with
            the panel's distinct ``feature_run_id`` values, empty without the column.
    """
    frames: dict[str, pd.DataFrame | None] = {}
    sources: dict[str, Any] = {}
    for name, location in config.inputs.model_dump().items():
        if location is None:
            frames[name] = None
            continue
        with fsspec.open(location, "rb") as file:
            data = file.read()
        sources[name] = {
            "location": location,
            "sha256": f"sha256:{hashlib.sha256(data).hexdigest()}",
        }
        frames[name] = pd.read_parquet(io.BytesIO(data))
    panel = frames["panel"]
    sources["feature_run_id"] = (
        sorted(str(value) for value in panel["feature_run_id"].unique())
        if "feature_run_id" in panel
        else []
    )
    return frames, sources


def write_sources(study_dir: Path, sources: dict[str, Any]) -> None:
    """Write ``read_inputs``' sources to ``inputs/sources.json``.

    Args:
        study_dir: The study folder.
        sources: ``read_inputs``' second value.
    """
    inputs = study_dir / "inputs"
    inputs.mkdir(exist_ok=True)
    (inputs / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")


def write_snapshots(study_dir: Path, prepared: PreparedStudy) -> None:
    """Write the trimmed inputs a study ran on under ``inputs/``, by Train's names.

    Args:
        study_dir: The study folder.
        prepared: ``prepare_study``'s result.
    """
    inputs = study_dir / "inputs"
    inputs.mkdir(exist_ok=True)
    for name, filename in _SNAPSHOTS.items():
        frame = getattr(prepared, name)
        if frame is not None:
            frame.to_parquet(inputs / filename, index=False)

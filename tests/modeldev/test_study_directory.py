import hashlib
import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import stand_in_models
import stand_in_wrapper

from fcstnyctaxi.models import naive
from modeldev._train import require_git_hash
from modeldev.evaluation import PreparedStudy, prepare_study
from modeldev.study_config import load_study_config, resolve_study
from modeldev.study_directory import create_study_directory, read_inputs, write_inputs

LocalStudy = Callable[[dict[str, Any]], Path]
PrepareVariant = Callable[..., PreparedStudy]
_DEPENDENCY_FILES = ("pyproject.toml", "uv.lock", ".python-version")


def _sha256(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def test_a_study_directory_reads_back_as_the_config_code_and_inputs_it_ran(
    study_root: Path, local_study: LocalStudy, tmp_path: Path
) -> None:
    """A replay starts from these files, so each must be what the study ran."""
    (study_root / "tracked.txt").write_text("edited\n")
    # The wrapper and its fit in two modules, the benchmark in a third.
    study_file = local_study(
        {
            "model.fit_predict_callable": "stand_in_wrapper.other_module_fit_predict",
            "benchmark.fit_predict_callable": "fcstnyctaxi.models.naive.naive_weekly",
        }
    )
    config = load_study_config(study_file)

    study_dir = create_study_directory(study_file, config)
    frames, sources = read_inputs(config)
    prepared = prepare_study(config, **frames)
    write_inputs(study_dir, sources, prepared)

    config_dir, code, inputs = (study_dir / n for n in ("config", "code", "inputs"))
    copies = {
        config_dir / "study.yaml": study_file,
        config_dir / "group_protocol.yaml": tmp_path / "group_protocol.yaml",
        code / "stand_in_wrapper.py": Path(stand_in_wrapper.__file__),
        code / "stand_in_models.py": Path(stand_in_models.__file__),
        code / "fcstnyctaxi.models.naive.py": Path(naive.__file__),
        **{code / name: study_root / name for name in _DEPENDENCY_FILES},
    }
    for copied, source in copies.items():
        assert copied.read_bytes() == source.read_bytes()
    stored = json.loads((config_dir / "resolved_study.json").read_text())
    assert stored == resolve_study(config)
    every_field = config.model_dump(mode="json")
    del every_field["search"]["n_trials"]
    assert stored["study"] == every_field
    git_hash = require_git_hash(study_root)
    diff = subprocess.run(
        ["git", "diff", "HEAD"], cwd=study_root, capture_output=True, check=True
    ).stdout
    assert git_hash.endswith("-dirty")
    assert b"+edited" in diff
    assert (code / "git_hash.txt").read_text().strip() == git_hash
    assert (code / "diff.patch").read_bytes() == diff
    for name in ("panel", "calendar", "additional_exog"):
        source = tmp_path / f"{name}.parquet"
        assert sources[name] == {"location": str(source), "sha256": _sha256(source)}
    assert sources["feature_run_id"] == ["run_1"]
    assert json.loads((inputs / "sources.json").read_text()) == sources
    snapshots = {
        "time_series_snapshot.parquet": prepared.panel,
        "fiscal_calendar.parquet": prepared.calendar,
        "additional_exog.parquet": prepared.additional_exog,
    }
    for filename, frame in snapshots.items():
        pd.testing.assert_frame_equal(pd.read_parquet(inputs / filename), frame)
    # A second write would mix two runs' inputs in one folder.
    with pytest.raises(FileExistsError):
        write_inputs(study_dir, sources, prepared)


def test_the_code_record_copies_the_module_of_each_callable_a_study_runs(
    study_root: Path, local_study: LocalStudy
) -> None:
    """A replay lacks any module left out; each path here names a module alone."""
    study_file = local_study(
        {
            "model.fit_predict_callable": "fcstnyctaxi.models.naive.naive_weekly",
            "model.fit_callable": None,
            "model.save_callable": (
                "fcstnyctaxi.models.xgboost_weekly.xgboost_weekly_save"
            ),
            "benchmark.fit_predict_callable": (
                "stand_in_wrapper.other_module_fit_predict"
            ),
            "benchmark.fit_callable": "stand_in_models.delegating_fit",
            # Never run, since no benchmark model is saved.
            "benchmark.save_callable": (
                "fcstnyctaxi.models.lightgbm_weekly.lightgbm_weekly_save"
            ),
        }
    )
    config = load_study_config(study_file)

    study_dir = create_study_directory(study_file, config)

    assert {path.name for path in (study_dir / "code").glob("*.py")} == {
        "fcstnyctaxi.models.naive.py",
        "fcstnyctaxi.models.xgboost_weekly.py",
        "stand_in_wrapper.py",
        "stand_in_models.py",
    }


def test_a_clean_tree_writes_no_patch(
    study_root: Path, local_study: LocalStudy
) -> None:
    """A replay applies diff.patch when there is one, and git refuses an empty patch."""
    study_file = local_study({})
    config = load_study_config(study_file)

    study_dir = create_study_directory(study_file, config)

    assert not require_git_hash(study_root).endswith("-dirty")
    assert not (study_dir / "code" / "diff.patch").exists()


def test_reading_skips_an_undeclared_file_and_lists_no_run_ids_for_a_bare_panel(
    local_study: LocalStudy, study_data: Any, tmp_path: Path
) -> None:
    """Inputs need not come from Feature, and an additional file is optional."""
    bare = study_data.panel.drop(columns="feature_run_id")
    bare.to_parquet(tmp_path / "bare_panel.parquet")
    config = load_study_config(
        local_study(
            {"inputs.panel": "bare_panel.parquet", "inputs.additional_exog": None}
        )
    )

    frames, sources = read_inputs(config)

    pd.testing.assert_frame_equal(frames["panel"], bare)
    assert frames["additional_exog"] is None
    assert "additional_exog" not in sources
    assert sources["feature_run_id"] == []


def test_a_dropped_additional_file_leaves_no_snapshot(
    prepare_variant: PrepareVariant, tmp_path: Path
) -> None:
    """prepare_study drops a file no feature comes from, so there is nothing to copy."""
    prepared = prepare_variant({"model.features.exog_features": ["fiscal_month"]})

    write_inputs(tmp_path, {}, prepared)

    assert prepared.additional_exog is None
    assert (tmp_path / "inputs" / "time_series_snapshot.parquet").exists()
    assert not (tmp_path / "inputs" / "additional_exog.parquet").exists()

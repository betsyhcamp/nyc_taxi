import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from modeldev.evaluation import PreparedStudy, evaluate_configuration
from modeldev.run_fixed import run_fixed

LocalStudy = Callable[[dict[str, Any]], Path]
PrepareVariant = Callable[..., PreparedStudy]


def test_a_fixed_run_records_each_window_under_one_key(
    study_root: Path, local_study: LocalStudy, prepare_variant: PrepareVariant
) -> None:
    """Both records are one study's, scored as an in-memory record call scores."""
    study_file = local_study({"search": None})

    study_dir = run_fixed(study_file)

    manifests = [
        json.loads((study_dir / folder / "manifest.json").read_text())
        for folder in ("validation", "sealed_test")
    ]
    in_memory = evaluate_configuration(
        prepare_variant({"search": None}),
        sampled={},
        window="validation",
        purpose="record",
    )
    log = (study_dir / "study.log").read_text().splitlines()
    named = [
        next(i for i, line in enumerate(log) if text in line)
        for text in (str(study_file), "validation recorded", "test recorded")
    ]
    assert study_dir.parent == study_root / "local_outputs" / "dev" / "modeldev"
    assert manifests[0]["comparable_group"] == manifests[1]["comparable_group"]
    pd.testing.assert_frame_equal(
        pd.read_parquet(study_dir / "validation" / "summary_metrics.parquet"),
        in_memory.scores.summary_metrics,
    )
    assert named == sorted(named)


def test_a_study_file_with_a_search_block_is_refused_before_any_input_is_read(
    study_root: Path, local_study: LocalStudy
) -> None:
    """Its searched parameters would run at the model's defaults, silently."""
    missing = {
        f"inputs.{name}": f"missing_{name}.parquet"
        for name in ("panel", "calendar", "additional_exog")
    }
    study_file = local_study(missing)

    with pytest.raises(ValueError, match=r"study\.yaml holds a search block"):
        run_fixed(study_file)

    assert not (study_root / "local_outputs").exists()


def test_a_study_with_no_test_window_records_validation_alone(
    study_root: Path, local_study: LocalStudy
) -> None:
    """Asking for a test record would fail only after validation's expensive work."""
    study_file = local_study({"search": None, "test_periods": None})
    study_dir = run_fixed(study_file)
    log = (study_dir / "study.log").read_text()

    # A notebook runs several studies in one process; each log holds only its own.
    run_fixed(study_file)

    assert (study_dir / "validation" / "manifest.json").exists()
    assert not (study_dir / "sealed_test").exists()
    assert (study_dir / "study.log").read_text() == log

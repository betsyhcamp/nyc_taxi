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


def test_a_fixed_run_records_each_window_as_a_record_call_scores_it(
    study_root: Path, local_study: LocalStudy, prepare_variant: PrepareVariant
) -> None:
    """Each window gets a finished record, scored as an in-memory record call scores,
    and the study's inputs record the panel's Feature run."""
    study_file = local_study({"search": None})

    study_dir = run_fixed(study_file)

    prepared = prepare_variant({"search": None})
    log = (study_dir / "study.log").read_text().splitlines()
    named = [
        next(i for i, line in enumerate(log) if text in line)
        for text in (str(study_file), "validation recorded", "test recorded")
    ]
    sources = json.loads((study_dir / "inputs" / "sources.json").read_text())
    assert study_dir.parent == study_root / "local_outputs" / "dev" / "modeldev"
    for window, folder in (("validation", "validation"), ("test", "sealed_test")):
        in_memory = evaluate_configuration(
            prepared, sampled={}, window=window, purpose="record"
        )
        assert (study_dir / folder / "manifest.json").exists()
        pd.testing.assert_frame_equal(
            pd.read_parquet(study_dir / folder / "summary_metrics.parquet"),
            in_memory.scores.summary_metrics,
        )
    assert sources["feature_run_id"] == ["run_1"]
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

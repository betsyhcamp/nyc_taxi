"""Score one fixed configuration from its study file, and record each window."""

import logging
from datetime import UTC, datetime
from pathlib import Path

from modeldev._train import get_project_root_dir
from modeldev.evaluation import evaluate_configuration, prepare_study
from modeldev.records import comparable_group_key, write_record
from modeldev.resolved_study import resolve_study
from modeldev.study_config import load_study_config
from modeldev.study_directory import (
    create_study_directory,
    read_inputs,
    write_snapshots,
    write_sources,
)


def run_fixed(study_file: Path) -> Path:
    """Score a study file's one configuration on each window, and record it.

    The study folder gets the config, code and inputs, a record per window and
    ``study.log``. An error propagates, leaving the window it hit without a record
    manifest, so the study reads as incomplete.

    Args:
        study_file: A study file with no ``search`` block.

    Raises:
        ValueError: If the study file holds a ``search`` block, or as
            ``load_study_config``, ``prepare_study`` and ``evaluate_configuration``
            raise.

    Returns:
        Path: The study folder.
    """
    config = load_study_config(study_file)
    if config.search is not None:
        raise ValueError(
            f"{study_file} holds a search block, which is run_study's; run_fixed "
            "scores one configuration."
        )
    resolved = resolve_study(config)
    study_dir = create_study_directory(study_file, config, resolved)
    logger = logging.getLogger("modeldev")
    handler = logging.FileHandler(study_dir / "study.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    previous_level = logger.level
    logger.addHandler(handler)
    # A handler alone writes nothing while the logger is left at NOTSET.
    logger.setLevel(logging.INFO)
    try:
        logger.info("study file %s", study_file)
        logger.info("group protocol %s", config.group_protocol)
        frames, sources = read_inputs(config)
        write_sources(study_dir, sources)
        prepared = prepare_study(config, resolved, **frames)
        write_snapshots(study_dir, prepared)
        key = comparable_group_key(prepared, resolved)
        # Validation first; prepared.pairs holds test first.
        for window in ("validation", "test"):
            if window not in prepared.pairs:
                continue
            started_at = datetime.now(UTC)
            evaluation = evaluate_configuration(
                prepared, sampled={}, window=window, purpose="record"
            )
            finished_at = datetime.now(UTC)
            write_record(
                study_dir,
                prepared,
                evaluation,
                window=window,
                comparable_group=key,
                started_at=started_at,
                finished_at=finished_at,
            )
            seconds = (finished_at - started_at).total_seconds()
            logger.info("%s recorded in %.1f s", window, seconds)
        folder = study_dir.relative_to(get_project_root_dir())
        message = (
            f"Study written to {study_dir}. Upload it: task sync-study STUDY={folder}"
        )
        print(message)
        logger.info(message)
    finally:
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(previous_level)
    return study_dir

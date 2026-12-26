import pytest

from fcstnyctaxi.lib.utils import get_project_root_dir
from modeldev.study_config import load_study_config

# Shipped study files, checked as tests/config/test_config_tree.py checks Train's.
_EXAMPLE_GROUP = get_project_root_dir() / "notebooks" / "studies" / "example"


@pytest.mark.parametrize(
    ("study_file", "searched"),
    [("xgboost_tuning.yaml", True), ("xgboost_incumbent.yaml", False)],
)
def test_each_example_study_file_loads_against_the_shipped_callables(
    study_file: str, searched: bool
) -> None:
    """Every check runs against the real callables, so the examples stay copyable."""
    config = load_study_config(_EXAMPLE_GROUP / study_file)

    assert (config.search is not None) == searched

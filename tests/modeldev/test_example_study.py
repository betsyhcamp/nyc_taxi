from fcstnyctaxi.lib.utils import get_project_root_dir
from modeldev.study_config import load_study_config

# A shipped config file, checked as tests/config/test_config_tree.py checks Train's.
_EXAMPLE = (
    get_project_root_dir() / "notebooks" / "studies" / "example" / "xgboost_tuning.yaml"
)


def test_the_example_study_config_file_loads_with_the_shipped_homes() -> None:
    """Every check runs against the real callables, so the example stays copyable."""
    config = load_study_config(_EXAMPLE)

    assert config.search_space

"""The command: ``uv run python -m modeldev fixed <study file>``."""

import argparse
from pathlib import Path

from modeldev.run_fixed import run_fixed


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m modeldev")
    commands = parser.add_subparsers(dest="command", required=True)
    fixed = commands.add_parser(
        "fixed", help="Score a study file's one configuration on each window."
    )
    fixed.add_argument("study_file", type=Path)
    run_fixed(parser.parse_args().study_file)


if __name__ == "__main__":
    main()

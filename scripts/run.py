"""CLI Runner: builds every object from config + files and starts the policy."""

import argparse

from visugrasp.config import Config
from visugrasp.policy import StackingPolicy


def build_policy(cfg: Config, offline: bool = False) -> StackingPolicy:
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser(prog="visugrasp")
    parser.add_argument(
        "--offline", action="store_true", help="use FolderCamera, no robot motion"
    )
    parser.add_argument("--cycles", type=int, default=None)
    args = parser.parse_args()

    # build every object from config + files
    # start the policy

    raise NotImplementedError


if __name__ == "__main__":
    main()

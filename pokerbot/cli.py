"""What the command lines share: choosing the strategy and saving results."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from pokerbot.strategy import GAPS, GtoStrategy


def add_strategy_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gaps", choices=GAPS, default="nearest",
                        help="what to do in situations the strategy does not cover")


def make_strategy(args) -> GtoStrategy:
    return GtoStrategy(gaps=args.gaps)


def check_folder(folder: Path) -> None:
    """Make the folder and write to it, so that a bad one is noticed before a long run."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as error:
        raise SystemExit(f"Cannot save in {folder}: {error.strerror}") from None


def check_file(path: Path) -> None:
    """The same for a file that will be written at the end."""
    if path.is_dir():
        raise SystemExit(f"Cannot save as {path}: it is a folder")
    check_folder(path.parent)


def commit() -> str | None:
    """The version of the code that is running, to be kept with every result."""
    folder = Path(__file__).resolve().parent.parent
    found = subprocess.run(["git", "-C", folder, "describe", "--always", "--dirty"],
                           capture_output=True, text=True).stdout.strip()
    return found or None

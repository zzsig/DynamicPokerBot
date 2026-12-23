"""What the command lines share: choosing the strategy and saving results."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from pokerbot.strategy import GAPS, GtoStrategy
from pokerbot.trained import TrainedStrategy


def add_strategy_options(parser: argparse.ArgumentParser) -> None:
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--gaps", choices=GAPS, default="nearest",
                        help="what to do in situations the strategy does not cover")
    choice.add_argument("--trained", type=Path, metavar="FOLDER",
                        help="play a strategy we trained ourselves instead of the published one")


def make_strategy(args) -> GtoStrategy | TrainedStrategy:
    return TrainedStrategy(args.trained) if args.trained else GtoStrategy(gaps=args.gaps)


def strategy_label(args) -> str:
    """Tells the strategies apart in the names of files."""
    return f"trained-{args.trained.resolve().name}" if args.trained else args.gaps


def strategy_details(args) -> dict:
    """What to keep with a result to know which strategy played."""
    return {"trained": str(args.trained)} if args.trained else {"gaps": args.gaps}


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

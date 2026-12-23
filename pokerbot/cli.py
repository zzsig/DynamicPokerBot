"""What the command lines share: choosing the strategy and saving results."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from pokerbot.search import SearchStrategy
from pokerbot.strategy import GAPS, GtoStrategy
from pokerbot.trained import TrainedStrategy


def add_strategy_options(parser: argparse.ArgumentParser, solve: bool = True) -> None:
    parser.add_argument("--gaps", choices=GAPS, default="nearest",
                        help="what to do in situations the published strategy does not cover")
    parser.add_argument("--trained", type=Path, metavar="FOLDER",
                        help="play a strategy we trained ourselves instead (see pokerbot/trained.py)")
    if solve:
        parser.add_argument("--solve", action="store_true",
                            help="work out the turn and river while playing (seconds per hand)")


def check_strategy(parser: argparse.ArgumentParser, args) -> None:
    if args.trained and args.gaps != "nearest":
        parser.error("--gaps only works with the published strategy")


def make_strategy(args) -> GtoStrategy | TrainedStrategy | SearchStrategy:
    strategy = TrainedStrategy(args.trained) if args.trained else GtoStrategy(gaps=args.gaps)
    return SearchStrategy(strategy) if getattr(args, "solve", False) else strategy


def strategy_label(args, solve: bool = True) -> str:
    """A name for the chosen strategy in file names, with or without the solving on top."""
    label = f"trained-{args.trained.resolve().name}" if args.trained else args.gaps
    return f"{label}-solve" if solve and getattr(args, "solve", False) else label


def strategy_details(args) -> dict:
    """The same choice, to be kept with a result."""
    chosen = {"trained": str(args.trained)} if args.trained else {"gaps": args.gaps}
    return {**chosen, "solve": getattr(args, "solve", False)}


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

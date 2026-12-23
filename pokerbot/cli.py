"""What the command lines share: choosing the strategy and saving results."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from pokerbot.depths import DepthStrategy, has_sizes
from pokerbot.stacks import AnyStack
from pokerbot.strategy import GAPS, GtoStrategy
from pokerbot.trained import TrainedStrategy


def add_strategy_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gaps", choices=GAPS, default="nearest",
                        help="what to do in situations the published strategy does not cover")


def add_trained_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--trained", type=Path, metavar="FOLDER",
                        help="play a strategy we trained ourselves instead: one "
                             "stack size (pokerbot/trained.py) or several (pokerbot/depths.py)")


def check_strategy(parser: argparse.ArgumentParser, args) -> None:
    if args.trained and args.gaps != "nearest":
        parser.error("--gaps only works with the published strategy")
    if args.trained and args.adapt:
        parser.error("--adapt only works with the published strategy")


def make_strategy(args) -> AnyStack | DepthStrategy:
    """The chosen strategy, able to play any stack up to 100 big blinds."""
    folder = getattr(args, "trained", None)  # some commands do not have this option
    if folder and has_sizes(folder):
        return DepthStrategy(folder)
    return AnyStack(TrainedStrategy(folder) if folder else GtoStrategy(gaps=args.gaps))


def strategy_label(args) -> str:
    """A name for the chosen strategy in file names."""
    return f"trained-{args.trained.resolve().name}" if args.trained else args.gaps


def strategy_details(args) -> dict:
    """The same choice, to be kept with a result."""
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

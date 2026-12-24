"""What the command lines share: choosing the strategy and saving results."""

import argparse
import shlex
import subprocess
import tempfile
from pathlib import Path

from pokerbot.depths import DepthStrategy, has_sizes
from pokerbot.stacks import AnyStack
from pokerbot.strategy import GAPS, GtoStrategy
from pokerbot.table import BIG_BLIND, STACK
from pokerbot.trained import TrainedStrategy


def add_strategy_options(parser: argparse.ArgumentParser) -> None:
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--gaps", choices=GAPS, default="nearest",
                        help="what to do in situations the strategy does not cover")
    choice.add_argument("--trained", type=Path, metavar="FOLDER",
                        help="play a strategy we trained ourselves instead: one for 100 big "
                             "blinds (pokerbot/trained.py) or several sizes (pokerbot/depths.py)")


def make_strategy(args) -> AnyStack | DepthStrategy:
    """The chosen strategy, able to play any stack up to 100 big blinds."""
    if not args.trained:
        return AnyStack(GtoStrategy(gaps=args.gaps))
    if has_sizes(args.trained):
        return DepthStrategy(args.trained)
    strategy = TrainedStrategy(args.trained)
    if strategy.stack != STACK:
        raise SystemExit(f"{args.trained} was trained for {strategy.stack / BIG_BLIND:g} big blinds "
                         "each. Pack it into a folder of sizes first: "
                         f"python -m pokerbot.depths SIZES --add {shlex.quote(str(args.trained))}")
    return AnyStack(strategy)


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

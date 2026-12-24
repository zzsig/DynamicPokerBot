"""What the command lines share: choosing the strategy and saving results."""

import argparse
import shlex
import subprocess
import tempfile
from pathlib import Path

from pokerbot.depths import DepthStrategy, has_sizes
from pokerbot.search import SearchStrategy, Settings
from pokerbot.stacks import AnyStack
from pokerbot.strategy import GAPS, GtoStrategy
from pokerbot.table import BIG_BLIND, STACK
from pokerbot.trained import TrainedStrategy


def add_strategy_options(parser: argparse.ArgumentParser, solve: bool = True) -> None:
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--gaps", choices=GAPS, default="nearest",
                        help="what to do in situations the published strategy does not cover")
    choice.add_argument("--trained", type=Path, metavar="FOLDER",
                        help="play a strategy we trained ourselves instead: one for 100 big "
                             "blinds (pokerbot/trained.py) or several sizes (pokerbot/depths.py)")
    if solve:
        parser.add_argument("--solve", nargs="?", const="turn", choices=("flop", "turn"),
                            metavar="FROM",
                            help="work out the turn and river while playing (seconds per hand), "
                                 "or with `--solve flop` the flop as well (slower)")


def make_strategy(args) -> AnyStack | DepthStrategy:
    """The chosen strategy, able to play any stack up to 100 big blinds.

    Solving takes both players to have 100 big blinds, so commands must not combine it with less.
    """
    first = getattr(args, "solve", None)
    if args.trained and has_sizes(args.trained):
        if first:
            raise SystemExit("--solve needs a strategy for 100 big blinds alone")
        return DepthStrategy(args.trained)
    strategy = TrainedStrategy(args.trained) if args.trained else GtoStrategy(gaps=args.gaps)
    if args.trained and strategy.stack != STACK:
        raise SystemExit(f"{args.trained} was trained for {strategy.stack / BIG_BLIND:g} big blinds "
                         "each. Pack it into a folder of sizes first: "
                         f"python -m pokerbot.depths SIZES --add {shlex.quote(str(args.trained))}")
    if first == "flop":
        strategy = SearchStrategy(strategy, Settings(first_street=first))
    elif first:
        strategy = SearchStrategy(strategy)
    return AnyStack(strategy)


def strategy_label(args, solve: bool = True) -> str:
    """A name for the chosen strategy in file names, with or without the solving on top."""
    label = f"trained-{args.trained.resolve().name}" if args.trained else args.gaps
    first = getattr(args, "solve", None) if solve else None
    return label + {None: "", "turn": "-solve", "flop": "-solve-flop"}[first]


def strategy_details(args) -> dict:
    """The same choice, to be kept with a result."""
    chosen = {"trained": str(args.trained)} if args.trained else {"gaps": args.gaps}
    first = getattr(args, "solve", None)
    return {**chosen, "solve": first is not None, "solve_from": first}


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

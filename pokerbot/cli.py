"""What the command lines share: choosing the strategy and saving results."""

import argparse
import shlex
import subprocess
import tempfile
from pathlib import Path

from pokerbot import download
from pokerbot.depths import DepthStrategy, has_sizes
from pokerbot.search import SearchStrategy, Settings
from pokerbot.stacks import AnyStack
from pokerbot.strategy import GAPS, GtoStrategy
from pokerbot.table import BIG_BLIND, STACK
from pokerbot.trained import TrainedStrategy


def add_strategy_options(parser: argparse.ArgumentParser, solve: bool = True) -> None:
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--trained", type=Path, metavar="FOLDER",
                        help="play another strategy we trained ourselves, not the one that "
                             "`python -m pokerbot.download` fetches: one for 100 big blinds "
                             "(pokerbot/trained.py) or several sizes (pokerbot/depths.py)")
    choice.add_argument("--published", dest="gaps", action="store_const", const="nearest",
                        help="play the published strategy that `python -m pokerbot.baseline` "
                             "fetches")
    choice.add_argument("--gaps", choices=GAPS,
                        help="the same, and what to do in situations it does not cover")
    if solve:
        parser.add_argument("--solve", nargs="?", const="turn", choices=("flop", "turn"),
                            metavar="FROM",
                            help="work out the turn and river while playing (seconds per hand), "
                                 "or with `--solve flop` the flop as well (slower)")


def trained_folder(args) -> Path | None:
    """Where the chosen strategy is if we trained it ourselves, and None for the published one."""
    return None if args.gaps else args.trained or download.folder()


def open_trained(folder: Path) -> AnyStack | DepthStrategy:
    """A strategy we trained ourselves, able to play any stack up to 100 big blinds."""
    if has_sizes(folder):
        return DepthStrategy(folder)
    trained = TrainedStrategy(folder)
    if trained.stack != STACK:
        raise SystemExit(f"{folder} was trained for {trained.stack / BIG_BLIND:g} big blinds "
                         "each. Pack it into a folder of sizes first: "
                         f"python -m pokerbot.depths SIZES --add {shlex.quote(str(folder))}")
    return AnyStack(trained)


def make_strategy(args) -> AnyStack | DepthStrategy | SearchStrategy:
    """The chosen strategy, able to play any stack up to 100 big blinds."""
    folder = trained_folder(args)
    if not args.gaps and not args.trained:
        download.check()
    strategy = AnyStack(GtoStrategy(gaps=args.gaps)) if args.gaps else open_trained(folder)
    first = getattr(args, "solve", None)
    if first == "flop":
        return SearchStrategy(strategy, Settings(first_street=first))
    return SearchStrategy(strategy) if first else strategy


def strategy_label(args, solve: bool = True) -> str:
    """A name for the chosen strategy in file names, with or without the solving on top."""
    label = args.gaps or f"trained-{trained_folder(args).resolve().name}"
    first = getattr(args, "solve", None) if solve else None
    return label + {None: "", "turn": "-solve", "flop": "-solve-flop"}[first]


def strategy_details(args) -> dict:
    """The same choice, to be kept with a result."""
    chosen = {"gaps": args.gaps} if args.gaps else {"trained": str(trained_folder(args))}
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

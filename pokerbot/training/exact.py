"""Score a strategy we trained ourselves without playing hands.

Playing hands one by one is slow, because the luck of the cards hides the result. Here every
pair of starting hands and every line of betting is worked out at once, weighted by how often it
happens. Only the board cards are sampled. The method is the public tree walk of Johanson and
others (2011, https://www.ijcai.org/Proceedings/11/Papers/054.pdf).

    python -m pokerbot.exact FOLDER --against OTHER_FOLDER
    python -m pokerbot.exact FOLDER --against always-calls
    python -m pokerbot.exact FOLDER --worst-case turn

The first two give what the strategy wins. Each round goes through all 1,755 different flops with
one random turn and river card each. The third gives what a perfect opponent wins. That opponent
plays the strategy itself until the given street and then the best answer to it, on random flops
with all turn and river cards. From before the flop it needs all flops, which can take hours.

There are two limits. Bets can only have the sizes that were trained, so both strategies need the
same betting tree, and a perfect opponent could win more with other sizes. And it only works for
strategies that never change, so not for the adapting bot or for solving during play.
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

import numpy as np

from pokerbot.game.suits import different_flops, flop_weight
from pokerbot.game.table import BIG_BLIND, SMALL_BLIND, STREETS
from pokerbot.shared.cli import check_folder, commit
from pokerbot.strategies.trained import TREE, TrainedStrategy
from pokerbot.training.before_flop import average_all_suits, before_flop, best_before_flop
from pokerbot.training.exact_flop import HANDS, Board, value_flop
from pokerbot.training.tree import AlwaysCalls, Shares, Tree

ALWAYS_CALLS = "always-calls"
PAIRS = HANDS * math.comb(50, 2)  # of hands that two players can hold
FLOPS_LEFT = math.comb(48, 3)     # for such a pair
DEALS = PAIRS * FLOPS_LEFT


@dataclass(frozen=True)
class Score:
    """Winnings in big blinds per 100 hands, with the half-width of the 95% range."""

    rate: float
    margin: float
    with_button: float
    without_button: float

    def __str__(self):
        return (f"{self.rate:+.2f} ± {self.margin:.2f} bb/100 ({self.with_button:+.2f} with the "
                f"button, {self.without_button:+.2f} without)")


def _score(seats, margin: float) -> Score:
    scale = 100 * SMALL_BLIND / BIG_BLIND
    without_button, with_button = (float(seat) * scale for seat in seats)
    return Score((with_button + without_button) / 2, margin * scale, with_button, without_button)


def students_t(freedom: int) -> float:
    """How many standard errors a 95% range reaches when the spread itself is an estimate from
    few numbers. With x = sqrt(freedom) * tan(angle), its density is a power of the cosine."""
    angles = np.linspace(0, math.pi / 2, 200_001)
    area = np.cumsum(np.cos(angles) ** (freedom - 1))
    return math.sqrt(freedom) * math.tan(np.interp(0.95 * area[-1], area, angles))


def versus(strategy: TrainedStrategy, other: TrainedStrategy | str, rounds: int = 4,
           seed: int = 1, workers: int = 1) -> tuple[Score, np.ndarray]:
    """What `strategy` wins against `other`, which can be ALWAYS_CALLS.

    Also returns the part that each flop adds in each round and seat, in small blinds a hand.
    """
    if rounds < 2:
        raise ValueError("At least two rounds are needed to know how exact the result is")
    tree = Tree(strategy.root)
    mine = Shares(strategy, tree)
    if other == ALWAYS_CALLS:
        theirs = AlwaysCalls(mine, tree)
    else:
        check_same_game(strategy, other)
        theirs = Shares(other, tree)
    before = [before_flop(tree, me, mine, theirs) for me in range(2)]

    def play(flop: int) -> list[list[float]]:
        by_player = [[{1: shares.flop(player, flop), **shares.late[player]}
                      for shares in (mine, theirs)] for player in range(2)]
        parts = []
        for round_ in range(rounds):
            board = Board(strategy, flop, Random(f"exact-{seed}-{round_}-{flop}"))
            parts.append([])
            for me, (own, reach, _) in enumerate(before):
                tables = [by_player[player][player != me] for player in range(2)]
                values = value_flop(tree, board, me, len(STREETS), tables, reach)
                parts[-1].append(flop_weight(flop) / DEALS * float((own * values).sum()))
        return parts

    with ThreadPoolExecutor(workers) as pool:
        parts = np.array(list(pool.map(play, range(len(different_flops())))))
    seats = [folds / PAIRS + part for (_, _, folds), part in zip(before, parts.mean(axis=1).sum(0))]
    spread = parts.mean(axis=2).var(axis=1, ddof=1).sum()
    return _score(seats, 1.96 * math.sqrt(spread / rounds)), parts


def worst_case(strategy: TrainedStrategy, street: str, flops: int = 12, seed: int = 1,
               workers: int = 1, report=lambda done, total: None) -> tuple[Score, np.ndarray]:
    """What an opponent wins who plays the strategy itself until `street` and perfectly after.

    Before the flop, a perfect opponent would fit its play to the flops in the sample. So from
    there this always takes all of them, and `flops` and `seed` do not matter. Also returns what
    each flop adds in each seat, in small blinds a hand. `report` is called after each flop.
    """
    tree = Tree(strategy.root)
    shares = Shares(strategy, tree)
    best_from = STREETS.index(street)
    before = [before_flop(tree, me, shares, shares) for me in range(2)]
    picked, weights = _pick_flops(flops if best_from else None, seed)

    def play(flop: int) -> list[np.ndarray]:
        board = Board(strategy, flop)
        tables = [{1: shares.flop(player, flop), **shares.late[player]} for player in range(2)]
        return [weights[flop] * value_flop(tree, board, me, best_from, tables, reach)
                for me, (_, reach, _) in enumerate(before)]

    parts, later = [], np.zeros((2, len(tree.starts), HANDS))
    with ThreadPoolExecutor(workers) as pool:
        for both in pool.map(play, picked):
            parts.append([float((own * values).sum()) / DEALS
                          for (own, _, _), values in zip(before, both)])
            if not best_from:
                later += average_all_suits(np.array(both))
            report(len(parts), len(picked))
    parts = np.array(parts)
    if not best_from:
        seats = [best_before_flop(tree, me, shares, later[me] / FLOPS_LEFT) / PAIRS
                 for me in range(2)]
        return _score(seats, 0.0), parts
    seats = [folds / PAIRS + part for (_, _, folds), part in zip(before, parts.sum(axis=0))]
    spread = parts.mean(axis=1).var(ddof=1) * flops
    return _score(seats, students_t(flops - 1) * math.sqrt(spread)), parts


def _pick_flops(count: int | None, seed: int) -> tuple[list[int], list[float]]:
    """Random flops, or all of them if `count` is None. Also how much each flop then counts."""
    weights = [flop_weight(flop) for flop in range(len(different_flops()))]
    if count is None:
        return list(range(len(weights))), weights
    if count < 2:
        raise ValueError("At least two flops are needed to know how exact the result is")
    picked = Random(f"exact-{seed}").choices(range(len(weights)), weights, k=count)
    return picked, [sum(weights) / count] * len(weights)


def check_same_game(strategy: TrainedStrategy, other: TrainedStrategy) -> None:
    """Both strategies are walked together, so they need the same bets and card groups."""
    if (strategy.folder / TREE).read_bytes() != (other.folder / TREE).read_bytes():
        raise ValueError("The two strategies were trained with different bets")
    ours, others = ([*one._groups, one._river_groups] for one in (strategy, other))
    if not all(map(np.array_equal, ours, others)):
        raise ValueError("The two strategies have different card groups")


def progress():
    """A `report` that says about once a minute how long the rest will take."""
    begin = shown = time.monotonic()

    def report(done: int, total: int) -> None:
        nonlocal shown
        now = time.monotonic()
        if done < total and now - shown >= 60:
            shown = now
            minutes = (now - begin) / done * (total - done) / 60
            left = f"{minutes / 60:.1f} hours" if minutes > 90 else f"{minutes:.0f} minutes"
            print(f"{done:,} of {total:,} flops done, about {left} left", file=sys.stderr)

    return report


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pokerbot.exact", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="a strategy from pokerbot.all_hands")
    question = parser.add_mutually_exclusive_group(required=True)
    question.add_argument("--against", metavar="FOLDER",
                          help=f"what it wins against another strategy, or {ALWAYS_CALLS}")
    question.add_argument("--worst-case", choices=STREETS, metavar="STREET",
                          help="what an opponent wins who plays perfectly from this street on")
    parser.add_argument("--rounds", type=int, default=4,
                        help="with --against: turn and river cards tried on each flop")
    parser.add_argument("--flops", type=int, default=12,
                        help="with --worst-case: random flops; from preflop it uses all 1,755")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--save", type=Path, metavar="FOLDER",
                        help="also save the raw results as JSON")
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    if min(args.rounds, args.flops) < 2:
        parser.error("--rounds and --flops must be at least 2")
    if args.save:
        check_folder(args.save)
    strategy = TrainedStrategy(args.folder)
    name = args.folder.resolve().name
    record = {"strategy": name, "seed": args.seed, "commit": commit()}
    if args.worst_case:
        if args.worst_case == STREETS[0]:
            print("This goes through all 1,755 flops and can take hours.", file=sys.stderr)
        score, parts = worst_case(strategy, args.worst_case, args.flops, args.seed, args.workers,
                                  progress())
        label = f"worst-case-{args.worst_case}-{name}"
        print(f"An opponent who plays perfectly from the {args.worst_case} on wins {score}.")
    else:
        other = args.against
        if other != ALWAYS_CALLS:
            other = TrainedStrategy(other)
            record["other_sha256"] = other.checksums()
        score, parts = versus(strategy, other, args.rounds, args.seed, args.workers)
        label = f"exact-{name}-against-{Path(args.against).resolve().name}"
        print(f"{name} wins {score} against {args.against}.")
    if args.save:
        record |= {"name": label, **asdict(score), "strategy_sha256": strategy.checksums(),
                   "small_blinds_by_flop": parts.tolist()}
        (args.save / f"{label}-seed-{args.seed}.json").write_text(json.dumps(record) + "\n")

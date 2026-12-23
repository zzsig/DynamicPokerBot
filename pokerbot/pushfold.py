"""The best way to play very short stacks if the button may only go all in or fold.

With a few big blinds left there is little to gain from smaller bets. All in or fold is then a game
small enough to solve almost exactly: how often each starting hand goes all in on the button, and
how often it calls in the big blind.

`python -m pokerbot.pushfold` makes `allin.npy` again: how often each of the 169 starting hands
beats each other one when all the cards are dealt.
"""

import argparse
import os
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy as np

from pokerbot.boards import HOLDS, hand_values
from pokerbot.cards import COMBOS, DECK, preflop_class
from pokerbot.match import run_parallel
from pokerbot.table import BIG_BLIND, SMALL_BLIND

TABLE = Path(__file__).with_name("allin.npy")
SCALE = 65535  # the table keeps each share of wins as a whole number up to this
CLASSES = tuple(sorted({preflop_class(combo) for combo in COMBOS}))
CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}
ROUNDS = 1000


def _membership() -> np.ndarray:
    """One row per hand in COMBOS, with a 1 in the column of its starting hand."""
    member = np.zeros((len(COMBOS), len(CLASSES)), dtype=np.float64)
    member[range(len(COMBOS)), [CLASS_INDEX[preflop_class(combo)] for combo in COMBOS]] = 1
    return member


def _apart() -> np.ndarray:
    """Which pairs of hands share no card, so that both can be dealt."""
    holds = np.array([HOLDS[card] for card in DECK], dtype=np.float64)
    return holds.T @ holds == 0


@lru_cache(maxsize=1)
def _tables() -> tuple[np.ndarray, np.ndarray]:
    """(ways to deal each pair of starting hands, the first one's average result from -1 to 1)."""
    member = _membership()
    ways = member.T @ _apart() @ member
    return ways, 2 * (np.load(TABLE) / SCALE) - 1


@lru_cache(maxsize=1024)
def solve(stack: int) -> tuple[np.ndarray, np.ndarray]:
    """The chance that each starting hand goes all in on the button, and calls in the big blind.

    `stack` is what each player has, in chips. A big blind of the whole stack is all in already, so
    then the button's all-in is a call and there is nothing left to decide after it.
    """
    ways, result = _tables()
    small, big = min(SMALL_BLIND, stack), min(BIG_BLIND, stack)
    showdown = ways * result * stack
    totals = ways.sum(axis=1)
    push = call = np.ones(len(CLASSES))
    regrets = np.zeros((2, 2, len(CLASSES)))  # player, action (stay in or fold), hand
    sums = np.zeros((2, len(CLASSES)))
    for number in range(1, ROUNDS + 1):
        # Regret matching+, with later rounds counting more in the average.
        stay = ways @ (1 - call) * big + showdown @ call
        values = np.stack([stay, -small * totals])
        regrets[0] = np.maximum(regrets[0] + values - (push * values[0] + (1 - push) * values[1]), 0)
        push = _match(regrets[0])
        if stack > BIG_BLIND:
            values = np.stack([showdown @ push, -big * (ways @ push)])
            regrets[1] = np.maximum(
                regrets[1] + values - (call * values[0] + (1 - call) * values[1]), 0)
            call = _match(regrets[1])
        sums += number * np.stack([push, call])
    push, call = sums / (ROUNDS * (ROUNDS + 1) / 2)
    return push, call


def _match(regrets: np.ndarray) -> np.ndarray:
    total = regrets.sum(axis=0)
    return np.where(total > 0, regrets[0] / np.where(total > 0, total, 1), 0.5)


def shortfall(stack: int) -> float:
    """How much more both players together could win per hand, in chips, if each played perfectly
    against the solution. Zero would be an exact solution."""
    ways, result = _tables()
    push, call = solve(stack)
    small, big = min(SMALL_BLIND, stack), min(BIG_BLIND, stack)
    showdown = ways * result * stack
    stay = ways @ (1 - call) * big + showdown @ call
    button = np.maximum(stay, -small * ways.sum(axis=1)).sum()
    folded = small * float((ways @ (1 - push)).sum())
    if stack > BIG_BLIND:
        blind = np.maximum(showdown @ push, -big * (ways @ push)).sum() + folded
    else:
        blind = (showdown @ push).sum() + folded
    return float(button + blind) / ways.sum()


def make_table(boards: int, seed: int, workers: int) -> np.ndarray:
    """Deal out `boards` random boards and count the wins of every hand against every other."""
    parts = 64

    def part(number):
        rng, size = Random(f"allin-{seed}-{number}"), len(COMBOS)
        won, seen = np.zeros((size, size), np.float32), np.zeros((size, size), np.float32)
        for _ in range(boards // parts):
            board = rng.sample(DECK, 5)
            possible = np.flatnonzero(~np.any([HOLDS[card] for card in board], axis=0))
            values = hand_values(board, possible)
            place = np.ix_(possible, possible)
            won[place] += (np.sign(values[:, None] - values) + 1) / 2
            seen[place] += 1
        member, apart = _membership(), _apart()
        return member.T @ (won * apart) @ member, member.T @ (seen * apart) @ member

    counted = run_parallel(part, parts, workers)
    won, seen = sum(w for w, _ in counted), sum(s for _, s in counted)
    return np.round(won / seen * SCALE).astype(np.uint16)


def main():
    parser = argparse.ArgumentParser(description="Work out how often each hand wins all in.")
    parser.add_argument("--boards", type=int, default=64_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    np.save(TABLE, make_table(args.boards, args.seed, args.workers))
    print(f"Saved {TABLE}")


if __name__ == "__main__":
    main()

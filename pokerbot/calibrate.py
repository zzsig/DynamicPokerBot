"""Measure the baseline strategy's own habits, the starting point of every opponent model.

`python -m pokerbot.calibrate` plays the baseline against itself and saves how often it folds,
checks or calls, and raises in each kind of situation. Run it again whenever the baseline changes.
"""

import argparse
import hashlib
import os
import shlex
import sys
from collections import defaultdict
from pathlib import Path
from random import Random

import numpy as np

from pokerbot import baseline
from pokerbot.cli import add_strategy_options, make_strategy, strategy_label
from pokerbot.depths import DepthStrategy
from pokerbot.match import run_parallel
from pokerbot.opponent_model import LOOSENESS, Prior, legal_mask, style_likelihood
from pokerbot.public import KIND, HandRecord, walk
from pokerbot.search import SearchStrategy
from pokerbot.stacks import AnyStack
from pokerbot.table import BIG_BLIND, STACK, Hand, PlayerActed
from pokerbot.trained import TrainedStrategy

# In the folder of a strategy that comes with its habits already measured.
SHIPPED_HABITS = "habits.json"
# How many showdowns of evidence the starting belief about card choice is worth.
STYLE_SHOWDOWNS = 10


def fingerprint(strategy) -> str:
    """Changes when the strategy plays differently, whatever the cause."""
    rng, digest = Random("fingerprint"), hashlib.sha256()
    for number in range(40):
        hand = Hand.deal(rng, number % 2)
        while not hand.finished:
            decision = strategy.decide(hand.view())
            digest.update(repr([(str(a), round(p, 6)) for a, p in
                                zip(decision.actions, decision.probabilities)]).encode())
            hand.act(rng.choice([a for a in decision.actions if a.kind != "fold"]))
    return digest.hexdigest()[:16]


def check_sizes(strategy) -> None:
    """Habits are measured with 100 big blinds each, so that size must be there."""
    if isinstance(strategy, DepthStrategy) and STACK not in strategy.sizes:
        raise SystemExit(f"{strategy.folder} has no size for {STACK // BIG_BLIND} big blinds, "
                         "which adapting needs")


def self_play(strategy, seed: int, index: int) -> list[HandRecord]:
    """One hand of the baseline against itself, as seen from each seat."""
    rng = Random(f"calibrate-{seed}-{index}")
    hand = Hand.deal(rng, index % 2)
    while not hand.finished:
        hand.act(strategy.decide(hand.view()).pick(rng))
    history = tuple(hand.history)
    return [HandRecord(seat, hand.button, hand.holes[seat], history,
                       hand.holes[1 - seat] if hand.folded is None else None) for seat in (0, 1)]


def measure_prior(strategy, hands: int, seed: int = 1, workers: int = 1) -> Prior:
    check_sizes(strategy)
    records = [record for pair in run_parallel(lambda i: self_play(strategy, seed, i), hands,
                                               workers) for record in pair]
    counts = defaultdict(lambda: np.zeros(3))
    for record in records:
        for state, event in walk(record.history, record.button):
            if isinstance(event, PlayerActed) and event.seat != record.seat:
                counts[state.situation(event.seat)][KIND[event.action.kind]] += 1
    rates = {}
    for name, row in counts.items():
        smoothed = (row + 1) * legal_mask(name)
        rates[name] = smoothed / smoothed.sum()
    flat = np.zeros((len(LOOSENESS), len(LOOSENESS)))
    known_rates = Prior(rates, flat)
    showdowns = [record for record in records if record.shown is not None]
    logs = run_parallel(lambda i: style_likelihood(known_rates, showdowns[i]), len(showdowns),
                        workers)
    style = np.mean(logs, axis=0) * STYLE_SHOWDOWNS if logs else flat
    return Prior(rates, style - style.max(), fingerprint(strategy))


def stored(strategy):
    """The strategy that is looked up, without what `AnyStack` and the solving add to it.

    Opponent models start from its habits even when the bot solves. Measuring the habits of a
    solving bot would take hours, and solving itself takes the opponent to play like this.
    """
    while isinstance(strategy, (AnyStack, SearchStrategy)):
        strategy = strategy.base
    return strategy


def prior_path(label: str = "nearest") -> Path:
    """Where the habits are kept of the strategy that `cli.strategy_label` calls `label`."""
    return baseline.data_dir() / f"habits-{label}.json"


def load_prior(strategy, label: str = "nearest") -> Prior:
    """The habits of `strategy`, or of the stored one below it if it solves while playing."""
    strategy, path = stored(strategy), prior_path(label)
    check_sizes(strategy)
    ours = isinstance(strategy, (TrainedStrategy, DepthStrategy))
    if ours and not path.exists():
        shipped = strategy.folder / SHIPPED_HABITS
        path = shipped if shipped.exists() else path
    chosen = (f"--trained {shlex.quote(str(strategy.folder))}" if ours
              else f"--gaps {strategy.gaps}")
    command = f"python -m pokerbot.calibrate {chosen}"
    if sys.platform == "darwin":  # macOS does not reliably support the way workers are started
        command += " --workers 1"
    if not path.exists():
        raise FileNotFoundError(f"Run `{command}` first")
    prior = Prior.load(path)
    if prior.fingerprint != fingerprint(strategy):
        raise ValueError(f"The baseline has changed. Run `{command}` again")
    return prior


def main():
    parser = argparse.ArgumentParser(description="Measure the baseline's own habits.")
    parser.add_argument("--hands", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=1)
    add_strategy_options(parser, solve=False)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    path = prior_path(strategy_label(args))
    prior = measure_prior(make_strategy(args), args.hands, args.seed, args.workers)
    prior.save(path)
    print(f"Saved the habits of {len(prior.table)} kinds of situation in {path}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:  # it says what to run first
        sys.exit(str(error))

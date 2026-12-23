"""Measure the baseline strategy's own habits, the starting point of every opponent model.

`python -m pokerbot.calibrate` plays the baseline against itself and saves how often it folds,
checks or calls, and raises in each kind of situation. Run it again whenever the baseline changes.
"""

import argparse
import hashlib
import os
from collections import defaultdict
from pathlib import Path
from random import Random

# Every worker process does small sums, so extra threads in each only get in the way. This must
# be set before numpy is loaded.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from pokerbot import baseline
from pokerbot.match import run_parallel
from pokerbot.opponent_model import LOOSENESS, Prior, legal_mask, style_likelihood
from pokerbot.public import KIND, HandRecord, walk
from pokerbot.strategy import GAPS, THIN_RAISES, GtoStrategy
from pokerbot.table import Hand, PlayerActed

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


def prior_path(gaps: str = "nearest", thin_raises: str = "keep") -> Path:
    return baseline.data_dir() / f"habits-{gaps}-{thin_raises}.json"


def load_prior(strategy, path: Path) -> Prior:
    if not path.exists():
        raise FileNotFoundError("Run `python -m pokerbot.calibrate` first")
    prior = Prior.load(path)
    if prior.fingerprint != fingerprint(strategy):
        raise ValueError("The baseline has changed. Run `python -m pokerbot.calibrate` again")
    return prior


def main():
    parser = argparse.ArgumentParser(description="Measure the baseline's own habits.")
    parser.add_argument("--hands", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gaps", choices=GAPS, default="nearest")
    parser.add_argument("--thin-raises", choices=THIN_RAISES, default="keep")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    path = prior_path(args.gaps, args.thin_raises)
    prior = measure_prior(GtoStrategy(gaps=args.gaps, thin_raises=args.thin_raises), args.hands,
                          args.seed, args.workers)
    prior.save(path)
    print(f"Saved the habits of {len(prior.table)} kinds of situation in {path}")


if __name__ == "__main__":
    main()

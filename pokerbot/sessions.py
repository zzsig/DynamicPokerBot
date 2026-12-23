"""Measure the adapting bot over whole sessions, where it can learn from hand to hand.

`python -m pokerbot.sessions --set tuning` compares four players on the same cards:

- baseline: the near-GTO strategy, which never changes.
- adapting: starts knowing nothing about the opponent and learns during the session.
- wrong-model: does not learn; uses a model of a different opponent.
- average-model: does not learn; uses one model of all the tuning opponents together.

A session is played by two separate copies of the player, one for each side of every deal, so
neither sees a deal twice. Sessions are independent, so the 95% range is worked out over
sessions and never over hands.
"""

import argparse
import copy
import json
import os
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random

# Every worker process does small sums, so extra threads in each only get in the way. This must
# be set before numpy is loaded.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from pokerbot.adaptive import AdaptiveBot, AdaptSettings
from pokerbot.boards import warm_up
from pokerbot.calibrate import load_prior, prior_path
from pokerbot.cards import DECK
from pokerbot.match import Result, play_hand, run_parallel, summarize
from pokerbot.opponent_model import LearningSettings, OpponentModel
from pokerbot.opponents import GtoBot
from pokerbot.practice import (
    CONFIRM, EASIEST, HELD_OUT, NEAR_BASELINE, PRACTICE, TUNING, WRONG_MODEL)
from pokerbot.public import HandRecord
from pokerbot.strategy import GAPS, THIN_RAISES, GtoStrategy
from pokerbot.table import Hand

PLAYERS = ("baseline", "adapting", "wrong-model", "average-model")


def record_hand(hand: Hand, seat: int) -> HandRecord:
    """What `seat` may remember of a finished hand. Folded cards stay hidden."""
    shown = hand.holes[1 - seat] if hand.folded is None else None
    return HandRecord(seat, hand.button, hand.holes[seat], tuple(hand.history), shown)


def play_session(make_bot, make_opponent, hands: int, seed: int, index: int) -> np.ndarray:
    """The bot's winnings in chips for each deal, averaged over both sides of the deal."""
    winnings = np.zeros(hands)
    for side in (0, 1):
        bot, opponent = make_bot(), make_opponent()
        for number in range(hands):
            name = f"{seed}-{index}-{number}"
            deck = Random(f"session-{name}").sample(DECK, 9)
            if side:
                deck = deck[2:4] + deck[0:2] + deck[4:]
            hand = Hand(deck, (number + side) % 2)
            rngs = [Random(f"{who}-{name}-{side}") for who in ("bot", "opponent")]
            winnings[number] += play_hand(hand, (bot, opponent), rngs) / 2
            if hasattr(bot, "hand_over"):
                bot.hand_over(record_hand(hand, 0))
    return winnings


def train(model: OpponentModel, strategy, make_opponent, hands: int, seed: str) -> OpponentModel:
    """Let a model learn from `hands` hands against one opponent."""
    bot, opponent = AdaptiveBot(strategy, model), make_opponent()
    for number in range(hands):
        rng = Random(f"train-{seed}-{number}")
        hand = Hand.deal(rng, number % 2)
        play_hand(hand, (bot, opponent), (rng, rng))
        bot.hand_over(record_hand(hand, 0))
    return model


@dataclass
class Setup:
    """Everything a comparison needs, shared by the worker processes."""

    strategy: object
    prior: object
    adapt: AdaptSettings = AdaptSettings()
    learning: LearningSettings = LearningSettings()
    hands: int = 1000
    seed: int = 1

    def __post_init__(self):
        self.models = {}

    def prepare_models(self, names, workers: int) -> None:
        """Train the fixed models that the non-learning players use."""
        wanted = sorted({WRONG_MODEL[name] for name in names}) + ["average"]
        self.models = dict(zip(wanted, run_parallel(
            lambda i: self._train_fixed(wanted[i]), len(wanted), workers)))

    def _train_fixed(self, name: str) -> OpponentModel:
        model = OpponentModel(self.prior, self.learning)
        seed = f"{self.seed}-{name}"
        if name != "average":
            return train(model, self.strategy, self._opponent(name), self.hands, seed)
        makers = [self._opponent(other) for other in TUNING if other != "itself"]
        opponents = [make() for make in makers]
        return train(model, self.strategy, lambda: _Rotation(opponents), self.hands, seed)

    def _opponent(self, name):
        return lambda: PRACTICE[name](self.strategy, self.hands)

    def _player(self, player: str, opponent: str):
        if player == "baseline":
            return GtoBot(self.strategy)
        if player == "adapting":
            return AdaptiveBot.fresh(self.strategy, self.prior, self.adapt, self.learning)
        name = "average" if player == "average-model" else WRONG_MODEL[opponent]
        return AdaptiveBot(self.strategy, copy.deepcopy(self.models[name]), self.adapt,
                           learning=False)

    def session(self, player: str, opponent: str, index: int) -> np.ndarray:
        return play_session(lambda: self._player(player, opponent), self._opponent(opponent),
                            self.hands, self.seed, index)


class _Rotation:
    """Takes turns between several opponents, one hand each."""

    def __init__(self, opponents):
        self.opponents, self.turn = opponents, -1

    def new_hand(self):
        self.turn = (self.turn + 1) % len(self.opponents)
        self.opponents[self.turn].new_hand()

    def act(self, view, rng):
        return self.opponents[self.turn].act(view, rng)


def compare(setup: Setup, opponents, players, sessions: int, workers: int) -> dict:
    """{opponent: {player: chips per hand, one row per session and one column per hand}}."""
    jobs = [(o, i) for o in opponents for i in range(sessions)]

    def job(number):
        # One process plays all players on one session's cards, which reuses its card tables.
        opponent, index = jobs[number]
        return [setup.session(player, opponent, index) for player in players]

    warm_up()
    # Every job is about as long as the others, so hand them out one at a time.
    played = run_parallel(job, len(jobs), workers)
    results = {}
    for number, opponent in enumerate(opponents):
        rows = played[number * sessions:(number + 1) * sessions]
        results[opponent] = {player: np.array([row[p] for row in rows])
                             for p, player in enumerate(players)}
    return results


def t_quantile(degrees: int) -> float:
    """How many standard errors a 95% range needs when the spread itself is estimated."""
    if degrees < 5:
        return {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}[degrees]
    z, n = 1.96, degrees  # an expansion around the normal value, good to 0.01 from here on
    return (z + (z**3 + z) / (4 * n) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * n**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * n**3))


def summary(winnings: np.ndarray) -> Result:
    """The win rate, with the range worked out over sessions."""
    result = summarize(winnings.mean(axis=1).tolist(), 2 * winnings.shape[1])
    return replace(result, margin=result.margin * t_quantile(len(winnings) - 1) / 1.96)


def by_progress(gain: np.ndarray, parts: int = 4) -> list[Result]:
    """The gain in each part of the session, to show how fast the bot learns."""
    return [summary(part) for part in np.array_split(gain, parts, axis=1)]


def average_gain(results: dict, player: str, over: str, opponents) -> Result:
    """The gain of `player` over another one, averaged over opponents with equal weight.

    Different opponents share the same cards in a session, so sessions stay the unit.
    """
    return summary(np.mean([results[name][player] - results[name][over] for name in opponents],
                           axis=0))


def opponent_groups(names) -> dict[str, list[str]]:
    """The averages to report. Playing itself is a test of safety, so it counts toward none."""
    others = [name for name in names if name != "itself"]
    leaky = [name for name in others if name in NEAR_BASELINE]
    simple = [name for name in others if name not in NEAR_BASELINE]
    return {"near the baseline, with one leak": leaky,
            "with rules of their own": simple,
            "with rules of their own, without the easiest": [
                name for name in simple if name not in EASIEST],
            "all": others}


def report(results: dict) -> str:
    lines = []
    for opponent, played in results.items():
        lines.append(opponent)
        for player, winnings in played.items():
            lines.append(f"  {player:14}{summary(winnings)}")
        for player, over in _pairs(played):
            lines.append(f"  {player} over {over}: {summary(played[player] - played[over])}")
        if {"adapting", "baseline"} <= set(played):
            parts = by_progress(played["adapting"] - played["baseline"])
            lines.append("  adapting over baseline by quarter of the session: "
                         + ", ".join(f"{part.rate:+.0f} ± {part.margin:.0f}" for part in parts))
            half = by_progress(played["adapting"] - played["baseline"], 2)[1]
            lines.append(f"  adapting over baseline in the second half: {half}")
    for title, names in opponent_groups(results).items():
        if len(names) > 1:
            lines.append(f"average of {len(names)} opponents: {title}")
            lines += [f"  {player} over {over}: {average_gain(results, player, over, names)}"
                      for player, over in _pairs(results[names[0]])]
    return "\n".join(lines)


def _pairs(players) -> list[tuple[str, str]]:
    """Every comparison worth reporting: adapting with all, and each fixed model alone."""
    pairs = [("adapting", over) for over in players if over != "adapting"]
    pairs += [(fixed, "baseline") for fixed in ("wrong-model", "average-model")]
    return [(player, over) for player, over in pairs if player in players and over in players]


def save(path: Path, setup: Setup, results: dict, **details) -> None:
    """Keep every session's result by quarter, so that anyone can work out the numbers again."""
    folder = Path(__file__).resolve().parent.parent
    commit = subprocess.run(["git", "-C", folder, "describe", "--always", "--dirty"],
                            capture_output=True, text=True).stdout.strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "commit": commit or None, "strategy_sha256": setup.strategy.checksums(),
        "baseline_fingerprint": setup.prior.fingerprint, "seed": setup.seed,
        "hands": setup.hands, **details,
        "chips_per_hand_by_session_and_quarter": {
            opponent: {player: [[float(part.mean()) for part in np.array_split(row, 4)]
                                for row in winnings] for player, winnings in played.items()}
            for opponent, played in results.items()}}) + "\n")


def load(path: Path) -> dict:
    """Saved results, ready for `report`. Every hand gets its quarter's average."""
    saved = json.loads(path.read_text())
    sizes = [len(part) for part in np.array_split(np.zeros(saved["hands"]), 4)]
    return {opponent: {player: np.repeat(np.array(rows), sizes, axis=1)
                       for player, rows in played.items()}
            for opponent, played in saved["chips_per_hand_by_session_and_quarter"].items()}


def opponents_in(name: str) -> list[str]:
    """The opponents that `--set name` plays."""
    return list({"tuning": TUNING, "held-out": [*HELD_OUT, "itself"],
                 "confirm": [*CONFIRM, "itself"], "all": PRACTICE}[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=("tuning", "held-out", "confirm", "all"), default="tuning",
                        help="held-out and confirm also play the baseline itself")
    parser.add_argument("--opponent", choices=PRACTICE, action="append",
                        help="play only this opponent; may be repeated")
    parser.add_argument("--players", choices=PLAYERS, nargs="+", default=PLAYERS)
    parser.add_argument("--sessions", type=int, default=40)
    parser.add_argument("--hands", type=int, default=1000, help="deals in each session")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gaps", choices=GAPS, default="nearest")
    parser.add_argument("--thin-raises", choices=THIN_RAISES, default="keep")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--save", type=Path, metavar="FILE", help="save every session as JSON")
    parser.add_argument("--report", type=Path, metavar="FILE",
                        help="print the results in a saved file and play nothing")
    args = parser.parse_args()
    if args.report:
        print(report(load(args.report)))
        return
    if args.sessions < 2 or args.hands < 4:
        parser.error("needs at least 2 sessions of 4 hands")
    names = args.opponent or opponents_in(args.set)
    strategy = GtoStrategy(gaps=args.gaps, thin_raises=args.thin_raises)
    setup = Setup(strategy, load_prior(strategy, prior_path(args.gaps, args.thin_raises)),
                  hands=args.hands, seed=args.seed)
    if {"wrong-model", "average-model"} & set(args.players):
        setup.prepare_models(names, args.workers)
    results = compare(setup, names, args.players, args.sessions, args.workers)
    print(report(results))
    if args.save:
        save(args.save, setup, results, gaps=args.gaps, thin_raises=args.thin_raises)


if __name__ == "__main__":
    main()

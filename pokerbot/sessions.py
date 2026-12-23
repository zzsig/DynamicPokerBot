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
from dataclasses import dataclass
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
from pokerbot.practice import HELD_OUT, PRACTICE, TUNING, WRONG_MODEL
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


def summary(winnings: np.ndarray) -> Result:
    """The win rate, with the range worked out over sessions."""
    return summarize(winnings.mean(axis=1).tolist(), 2 * winnings.shape[1])


def by_progress(gain: np.ndarray, parts: int = 4) -> list[Result]:
    """The gain in each part of the session, to show how fast the bot learns."""
    return [summary(part) for part in np.array_split(gain, parts, axis=1)]


def average_gain(results: dict, player: str, opponents) -> Result:
    """The gain over `player`, averaged over the opponents with equal weight.

    Different opponents share the same cards in a session, so sessions stay the unit.
    """
    gains = [results[name]["adapting"] - results[name][player] for name in opponents]
    return summary(np.mean(gains, axis=0))


def report(results: dict) -> str:
    lines = []
    for opponent, played in results.items():
        lines.append(opponent)
        for player, winnings in played.items():
            lines.append(f"  {player:14}{summary(winnings)}")
        if "adapting" not in played:
            continue
        for player, winnings in played.items():
            if player != "adapting":
                lines.append(f"  gain over {player:14}{summary(played['adapting'] - winnings)}")
        if "baseline" in played:
            parts = by_progress(played["adapting"] - played["baseline"])
            lines.append("  gain over baseline by quarter of the session: "
                         + ", ".join(f"{part.rate:+.0f} ± {part.margin:.0f}" for part in parts))
    # Playing itself is a test of safety, so it does not count toward the average.
    names = [name for name in results if name != "itself"]
    if len(names) > 1 and "adapting" in results[names[0]]:
        lines.append(f"average over {len(names)} opponents, without itself")
        lines += [f"  gain over {player:14}{average_gain(results, player, names)}"
                  for player in results[names[0]] if player != "adapting"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=("tuning", "held-out", "all"), default="tuning",
                        help="held-out also plays the baseline itself")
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
    args = parser.parse_args()
    if args.sessions < 2 or args.hands < 4:
        parser.error("needs at least 2 sessions of 4 hands")
    names = args.opponent or list(
        {"tuning": TUNING, "held-out": [*HELD_OUT, "itself"], "all": PRACTICE}[args.set])
    strategy = GtoStrategy(gaps=args.gaps, thin_raises=args.thin_raises)
    setup = Setup(strategy, load_prior(strategy, prior_path(args.gaps, args.thin_raises)),
                  hands=args.hands, seed=args.seed)
    if {"wrong-model", "average-model"} & set(args.players):
        setup.prepare_models(names, args.workers)
    results = compare(setup, names, args.players, args.sessions, args.workers)
    print(report(results))
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps({
            "seed": args.seed, "hands": args.hands, "gaps": args.gaps,
            "thin_raises": args.thin_raises, "sessions": args.sessions,
            "baseline_fingerprint": setup.prior.fingerprint,
            "chips_per_hand_by_session_and_quarter": {
                opponent: {player: [[float(part.mean()) for part in np.array_split(row, 4)]
                                    for row in winnings] for player, winnings in played.items()}
                for opponent, played in results.items()}}) + "\n")


if __name__ == "__main__":
    main()

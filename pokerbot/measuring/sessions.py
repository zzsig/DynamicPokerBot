"""Measure the adapting bot over whole sessions, where it can learn from hand to hand.

`python -m pokerbot.sessions --set tuning` compares players on the same cards:

- baseline: the near-GTO strategy, which never changes.
- adapting: starts knowing nothing about the opponent and learns during the session.
- candidate, with `--try cap=0.6 worthwhile=100`: adapting, with those settings changed.
- exploiting, with `--players exploiting`: solves the turn and river against the opponent's habits,
  which takes seconds per hand.

The opponents that play a strategy with a fault use the bot's own stored strategy. To compare bots
that play different strategies, give them the same opponents with `--opponents-from published`.
To meet strong players who don't play the bot's own strategy, name the folder of another one there.

A session is played by two separate copies of the player, one for each side of every deal, so
neither sees a deal twice. Sessions are independent, so the 95% range is worked out over
sessions and never over hands.
"""

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from random import Random

import numpy as np

from pokerbot.adapting.adaptive import AdaptSettings, AdaptiveBot
from pokerbot.adapting.beliefs import LearningSettings
from pokerbot.adapting.calibrate import load_prior, stored
from pokerbot.adapting.exploit import ExploitingBot
from pokerbot.adapting.opponent_model import OpponentModel
from pokerbot.game.boards import warm_up
from pokerbot.game.cards import DECK
from pokerbot.game.public import record_hand
from pokerbot.game.table import BIG_BLIND, STACK, Hand
from pokerbot.measuring.match import Result, play_hand, summarize
from pokerbot.opponents.practice import (
    CONFIRM, EASIEST, HELD_OUT, NEAR_BASELINE, OPENINGS, PRACTICE, RETUNED, TUNING,
)
from pokerbot.shared.cli import (
    add_stack_option, add_strategy_options, check_file, commit, make_strategy, open_trained,
    strategy_details, strategy_label,
)
from pokerbot.shared.parallel import run_parallel
from pokerbot.strategies.bot import GtoBot
from pokerbot.strategies.strategy import GtoStrategy

# Each entry makes a new player from the `Setup`.
PLAYERS = {
    "baseline": lambda s: GtoBot(s.strategy),
    "adapting": lambda s: AdaptiveBot.fresh(s.strategy, s.prior),
    "candidate": lambda s: AdaptiveBot.fresh(s.strategy, s.prior, *s.candidate),
    "exploiting": lambda s: ExploitingBot.fresh(stored(s.strategy), s.prior),
}
# What `--set` can name. All but tuning also play the baseline itself.
SETS = {"tuning": [*TUNING], "held-out": [*HELD_OUT, "itself"], "confirm": [*CONFIRM, "itself"],
        "openings": [*OPENINGS, "itself"], "retuned": [*RETUNED, "itself"], "all": [*PRACTICE]}


def play_session(make_bot, make_opponent, hands: int, seed: int, index: int,
                 stack: int = STACK) -> np.ndarray:
    """The bot's winnings in chips for each deal, averaged over both sides of the deal."""
    winnings = np.zeros(hands)
    for side in (0, 1):
        bot, opponent = make_bot(), make_opponent()
        for number in range(hands):
            name = f"{seed}-{index}-{number}"
            deck = Random(f"session-{name}").sample(DECK, 9)
            if side:
                deck = deck[2:4] + deck[0:2] + deck[4:]
            hand = Hand(deck, (number + side) % 2, stack)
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
    hands: int = 1000
    seed: int = 1
    candidate: tuple[AdaptSettings, LearningSettings] | None = None
    # What the opponents play that follow a strategy: the bot's own stored one unless given. They
    # never solve, which would be slow.
    opponent_strategy: object = None
    # Deals played before each session on the stored strategy, which is quick, and not counted. A
    # bot that solves can then start its slow deals with something learned. The bot plays them with
    # the normal `AdaptSettings`, also when it is a candidate with others. Both always have the full
    # stack in them, because the bot learns nothing from short ones.
    learn_first: int = 0
    stack: int = STACK  # what both have at the start of every deal that counts

    def __post_init__(self):
        if self.opponent_strategy is None:
            self.opponent_strategy = stored(self.strategy)

    def _opponent(self, name):
        return lambda: PRACTICE[name](self.opponent_strategy, self.learn_first + self.hands)

    def session(self, player: str, opponent: str, index: int) -> np.ndarray:
        make_opponent, met = self._opponent(opponent), []

        def make_bot():
            bot = PLAYERS[player](self)
            if self.learn_first:
                # The opponent goes on from here, so it must play these deals for every player.
                model = bot.model if hasattr(bot, "model") else OpponentModel(self.prior)
                met.append(make_opponent())
                train(model, stored(self.strategy), lambda: met[-1], self.learn_first,
                      f"{self.seed}-{index}-{len(met)}-first")
            return bot

        return play_session(make_bot, lambda: met[-1] if met else make_opponent(),
                            self.hands, self.seed, index, self.stack)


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
    """Every comparison worth reporting: each player over the baseline and over adapting."""
    return [(player, over) for player in players for over in ("baseline", "adapting")
            if over in players and player not in ("baseline", over)]


def save(path: Path, setup: Setup, results: dict, **details) -> None:
    """Keep every session's result by quarter, so that anyone can work out the numbers again."""
    path.write_text(json.dumps({
        "commit": commit(), "strategy_sha256": setup.strategy.checksums(),
        "baseline_fingerprint": setup.prior.fingerprint, "seed": setup.seed,
        "hands": setup.hands, "learn_first": setup.learn_first, "stack": setup.stack,
        "adapt": asdict(AdaptSettings()), **details,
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


def load_together(paths) -> dict:
    """Saved results of different players on the same cards, as if they had been one run."""
    alike = ("strategy_sha256", "seed", "hands", "learn_first", "stack", "opponents_from", "solve",
             "solve_from", "gaps")
    details = [json.loads(path.read_text()) for path in paths]
    commits = {detail["commit"] for detail in details}
    if len(commits) > 1:
        print(f"Warning: these results come from different code: {', '.join(map(str, commits))}",
              file=sys.stderr)
    results = load(paths[0])
    for path, detail in zip(paths[1:], details[1:]):
        more = load(path)
        different = [key for key in alike if detail.get(key) != details[0].get(key)]
        if different or list(more) != list(results):
            raise ValueError(f"{path} is not from the same cards and opponents as {paths[0]}: "
                             + (", ".join(different) or "opponents"))
        for opponent, played in more.items():
            repeated = set(played) & set(results[opponent])
            if repeated:
                raise ValueError(f"{path} repeats the player {', '.join(sorted(repeated))}")
            if any(rows.shape != next(iter(results[opponent].values())).shape
                   for rows in played.values()):
                raise ValueError(f"{path} has a different number of sessions")
            results[opponent] |= played
    return results


def changed_settings(changes) -> tuple[AdaptSettings, LearningSettings]:
    """The normal settings with changes such as "cap=0.6", for the candidate."""
    result = []
    changes = dict(change.partition("=")[::2] for change in changes)
    for normal in (AdaptSettings(), LearningSettings()):
        mine = [field.name for field in fields(normal) if field.name in changes]
        result.append(replace(normal, **{name: float(changes.pop(name)) for name in mine}))
    if changes:
        raise ValueError(f"unknown settings: {', '.join(changes)}")
    if not 0 <= result[0].cap <= 1:  # this also refuses nan
        raise ValueError("cap must be from 0 to 1")
    return tuple(result)


def opponents_strategy(name: str):
    """What `--opponents-from` names, or None for the bot's own strategy."""
    if name == "own":
        return None
    return GtoStrategy() if name == "published" else stored(open_trained(Path(name)))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=SETS, default="tuning")
    parser.add_argument("--opponent", choices=PRACTICE, action="append",
                        help="play only this opponent; may be repeated")
    parser.add_argument("--players", choices=PLAYERS, nargs="+", default=["baseline", "adapting"])
    parser.add_argument("--try", dest="changes", nargs="+", metavar="NAME=VALUE",
                        help="also play the candidate, which has these settings changed")
    parser.add_argument("--opponents-from", default="own", metavar="STRATEGY",
                        help="the strategy that `itself` and the opponents with a fault play: "
                             "`own`, `published`, or the folder of a trained one")
    parser.add_argument("--sessions", type=int, default=40)
    parser.add_argument("--hands", type=int, default=1000, help="deals in each session")
    add_stack_option(parser)
    parser.add_argument("--seed", type=int, default=1)
    add_strategy_options(parser)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--save", type=Path, metavar="FILE", help="save every session as JSON")
    parser.add_argument("--learn-first", type=int, default=0, metavar="DEALS",
                        help="learn from this many quick deals before each session")
    parser.add_argument("--report", type=Path, metavar="FILE", nargs="+",
                        help="print saved results and play nothing; several files must hold "
                             "different players on the same cards")
    return parser


def find_players(parser: argparse.ArgumentParser, args) -> tuple[list[str], tuple | None]:
    """Who plays, and the settings of the candidate if there is one."""
    if not args.changes:
        if "candidate" in args.players:
            parser.error("the candidate needs --try")
        return args.players, None
    try:
        candidate = changed_settings(args.changes)
    except ValueError as error:
        parser.error(f"--try: {error}")
    return [*dict.fromkeys([*args.players, "candidate"])], candidate


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.report:
        print(report(load_together(args.report)))
        return
    if args.learn_first < 0:
        parser.error("--learn-first cannot be negative")
    if args.sessions < 2 or args.hands < 4:
        parser.error("needs at least 2 sessions of 4 hands")
    players, candidate = find_players(parser, args)
    if args.save:
        check_file(args.save)
    strategy = make_strategy(args)
    setup = Setup(strategy, load_prior(strategy, strategy_label(args)),
                  hands=args.hands, seed=args.seed, candidate=candidate,
                  opponent_strategy=opponents_strategy(args.opponents_from),
                  learn_first=args.learn_first, stack=args.stack * BIG_BLIND)
    results = compare(setup, args.opponent or SETS[args.set], players, args.sessions, args.workers)
    print(report(results))
    if args.save:
        details = {"candidate": [asdict(part) for part in candidate]} if candidate else {}
        save(args.save, setup, results, **strategy_details(args),
             opponents_from=args.opponents_from, **details)

"""Compare ways of playing the turn and river against near-GTO opponents with a leak.

`python -m pokerbot.late --opponent leaky-folds` compares:

- adapting: `AdaptiveBot`, which looks one action ahead.
- solving: `SearchStrategy`, which solves the hand without regard to the opponent.
- both: `ExploitStrategy`, which solves the hand against the opponent's habits.

Solving takes seconds, so this measures as much as possible per hand solved. In each session the
adapting bot first learns about the opponent. It then plays on, and each time a hand reaches the
turn with chips left to bet, every player finishes that same hand several times, with what has
been learned so far. All play alike before the turn, so other hands add no difference.

`--players` also knows "adapting-solved", which adapts one action ahead on top of solving, as the play
page does, and "small-bets", which is "both" without the bigger bets of `ExploitStrategy`.
`--set practice` plays the people in `weak` instead of near-GTO opponents.

We know how all of them play, so luck can be taken out without changing the average: each time the
hand is played on, both players get new cards that fit their betting so far, and a showdown counts
as its average result against every hand the opponent could hold.

`python -m pokerbot.late --attack` measures the worst case instead. A player shows a big false
habit while the bot learns. Then an attacker who knows exactly how the bot plays the turn and
river now attacks it, and attacks plain solving on the same cards. The bot stops learning, so it
never finds out, which favours the attacker.
"""

import argparse
import copy
import json
import os
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np

from pokerbot.adaptive import AdaptiveBot, AdaptSettings
from pokerbot.attack import Attacker, attack_hand
from pokerbot.boards import HOLDS, warm_up
from pokerbot.calibrate import load_prior
from pokerbot.cards import COMBOS, DECK
from pokerbot.cli import (
    add_strategy_options, check_file, commit, make_strategy, strategy_details,
    strategy_label)
from pokerbot.exploit import ExploitStrategy
from pokerbot.match import run_parallel
from pokerbot.mislead import HABITS
from pokerbot.opponent_model import OpponentModel
from pokerbot.opponents import GtoBot
from pokerbot.practice import PRACTICE, LeakyBot, PickyLeakyBot
from pokerbot.score import SETS
from pokerbot.search import SOLVED_STREETS, SearchStrategy, Settings, views
from pokerbot.sessions import record_hand, summary, train
from pokerbot.table import Hand
from pokerbot.weak import KnownPerson, Person

PLAYERS = ("adapting", "solving", "both")
ALL_PLAYERS = (*PLAYERS, "adapting-solved", "small-bets")


class KnownStrategy:
    """How a `GtoBot` or `LeakyBot` plays, in the form that `Attacker` reads."""

    def __init__(self, bot):
        self.bot, self.base = bot, bot.strategy

    def spot(self, view):
        return view, self.base.spot(view)

    def card_group(self, hole, board):
        picked = not isinstance(self.bot, PickyLeakyBot) or self.bot.picks(hole, board)
        return picked, self.base.card_group(hole, board)

    def decide_for(self, spot, group):
        decision = self.base.decide_for(spot[1], group[1])
        if group[0] and isinstance(self.bot, LeakyBot):
            return self.bot.leak(spot[0], decision)
        return decision


class Observer(Attacker):
    """Knows how likely each player is to hold each hand. The bot is in seat 0."""

    def watch(self, hand: Hand, bot: AdaptiveBot) -> None:
        """Take in a hand that `bot` played up to here."""
        self.new_hand()
        self.weights = np.ones(len(COMBOS))  # the bot's own cards are drawn again too
        self._update(0, hand.button, hand.holes[0], tuple(hand.history), hand.stack)
        self.theirs = self.weights
        self.ours = np.ones(len(COMBOS))
        for card in hand.board:
            self.ours[HOLDS[card]] = 0
        for view, action in views(hand.button, hand.stack, tuple(hand.history)):
            if view.seat == 0:
                for i in np.flatnonzero(self.ours):
                    self.ours[i] *= bot.decide(replace(view, hole=COMBOS[i])).probability(action)

    def another_deal(self, hand: Hand, rng: Random) -> Hand:
        """The same hand so far, with new cards for both players and a new river."""
        while True:
            ours, theirs = (COMBOS[rng.choices(range(len(COMBOS)), weights)[0]]
                            for weights in (self.ours, self.theirs))
            if not set(ours) & set(theirs):
                break
        known = (*ours, *theirs, *hand.board)
        rest = rng.sample([card for card in DECK if card not in known], 5 - len(hand.board))
        new = Hand([*known, *rest], hand.button, hand.stack)
        for event in hand.history:
            if hasattr(event, "action"):
                new.act(event.action)
        self.weights = self.theirs.copy()
        self._remove(ours)
        return new

    def finish(self, hand: Hand, bot, opponent, rngs) -> float:
        """Play the latest deal to its end and return the bot's average result in chips."""
        observer = copy.copy(self)  # each ending narrows the opponent's hands in its own way
        observer.weights = self.weights.copy()
        observer._groups, observer._outcomes = dict(self._groups), {}
        while not hand.finished:
            board, seat = hand.board, hand.actor
            hand.act((bot, opponent)[seat].act(hand.view(), rngs[seat]))
        if hand.folded is not None:
            return float(hand.winnings()[0])
        return observer.expected_showdown(hand, 0, board, rngs[0])


def make_players(strategy, model: OpponentModel, settings: AdaptSettings,
                 solving: Settings) -> dict:
    """Every way to play the turn and river, all with what `model` has learned."""
    return {
        "adapting": AdaptiveBot(strategy, model, settings),
        "solving": GtoBot(SearchStrategy(strategy, solving)),
        "adapting-solved": AdaptiveBot(SearchStrategy(strategy, solving), model, settings),
        "small-bets": GtoBot(ExploitStrategy(strategy, model, solving, settings, False)),
        "both": GtoBot(ExploitStrategy(strategy, model, solving, settings)),
    }


def play_session(strategy, prior, make_opponent, learn: int, deals: int, repeats: int, seed: int,
                 index: int, players=PLAYERS, settings: AdaptSettings = AdaptSettings(),
                 solving: Settings = Settings(), every: int = 1) -> np.ndarray:
    """Average chips won in each measured deal (columns) by each player (rows).

    After `learn` deals, one in `every` of the next `deals` is measured. See the top of the file.
    """
    opponent, model = make_opponent(), OpponentModel(prior)
    bots = make_players(strategy, model, settings, solving)
    adapting, bots = bots["adapting"], [bots[player] for player in players]
    observer = Observer(KnownPerson(opponent) if isinstance(opponent, Person)
                        else KnownStrategy(opponent))
    results = np.zeros((len(players), deals // every))
    for number in range(learn + deals // every * every):
        name = f"late-{seed}-{index}-{number}"
        rng = Random(name)
        hand = Hand.deal(rng, number // every % 2 if every % 2 == 0 else number % 2)
        opponent.new_hand()
        while not hand.finished and hand.street not in SOLVED_STREETS:
            hand.act((adapting, opponent)[hand.actor].act(hand.view(), rng))
        place, left = divmod(number - learn, every)
        if number >= learn and not left and not hand.finished:
            for bot in bots:
                if isinstance(bot.strategy, ExploitStrategy):
                    bot.strategy.forget()
            observer.watch(hand, adapting)
            for repeat in range(repeats):
                deal = observer.another_deal(hand, Random(f"{name}-{repeat}"))
                for row, bot in enumerate(bots):
                    rngs = [Random(f"{name}-{repeat}-{who}") for who in ("bot", "opponent")]
                    results[row, place] += observer.finish(
                        copy.deepcopy(deal), bot, opponent, rngs) / repeats
        while not hand.finished:
            hand.act((adapting, opponent)[hand.actor].act(hand.view(), rng))
        adapting.hand_over(record_hand(hand, 0))
    return results


def attack_session(strategy, prior, habit: str, mislead: int, deals: int, seed: int, index: int,
                   settings: AdaptSettings = AdaptSettings(),
                   solving: Settings = Settings()) -> np.ndarray:
    """An attacker's chips in each deal from plain solving and from `ExploitStrategy` (rows)."""
    model = train(OpponentModel(prior), strategy, lambda: LeakyBot(strategy, *HABITS[habit]),
                  mislead, f"late-{seed}-{index}")
    targets = SearchStrategy(strategy, solving), ExploitStrategy(strategy, model, solving, settings)
    return np.array([[attack_hand(Attacker(target, "turn"), seed, index * deals + number)
                      for number in range(deals)] for target in targets])


def attack_report(results: dict) -> str:
    """`results` is {habit: {player: the attacker's chips by session and deal}}."""
    lines, costs = [], []
    for habit, lost in results.items():
        costs.append(lost["both"] - lost["solving"])
        lines += [f"false habit: {habit}",
                  *(f"  wins from {player}: {_rate(lost[player])}" for player in lost),
                  f"  cost of using habits: {_rate(costs[-1])}"]
    lines.append(f"average cost: {_rate(np.mean(costs, axis=0))}")
    return "\n".join(lines)


def differences(results: dict) -> dict[tuple[str, str], np.ndarray]:
    """{(player, over): the difference in chips, one row per session and column per deal}."""
    pairs = [("both", other) for other in ALL_PLAYERS if other != "both"] + [
        ("solving", "adapting")]
    return {(a, b): results[a] - results[b] for a, b in pairs if a in results and b in results}


def report(results: dict) -> str:
    """`results` is {opponent: {player: chips, one row per session and column per deal}}."""
    lines, every = [], {}
    for opponent, played in results.items():
        lines.append(opponent)
        for pair, difference in differences(played).items():
            lines.append(f"  {pair[0]} over {pair[1]}: {_rate(difference)}")
            if opponent != "itself":
                every.setdefault(pair, []).append(difference)
    for (player, over), rows in every.items():
        if len(rows) > 1:  # the opponents share their deals, so a session stays the unit
            lines.append(f"average of {len(rows)}, {player} over {over}: "
                         f"{_rate(np.mean(rows, axis=0))}")
    return "\n".join(lines)


def _rate(difference: np.ndarray) -> str:
    result = summary(difference)
    return f"{result.rate:+.1f} ± {result.margin:.1f} bb/100"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attack", action="store_true", help="measure the worst case instead")
    changing = "leaky-switches", "leaky-tightens-up"  # `KnownStrategy` cannot follow these
    known = [name for name in PRACTICE if name.startswith("leaky-") and name not in changing]
    parser.add_argument("--opponent", choices=[*known, "itself", *SETS["practice"]],
                        action="append", help="may be repeated")
    parser.add_argument("--set", choices=SETS, help="play a whole set of weak players")
    parser.add_argument("--players", choices=ALL_PLAYERS, nargs="+", default=PLAYERS)
    parser.add_argument("--sessions", type=int, default=8)
    parser.add_argument("--learn", type=int, default=300, help="deals before measuring starts")
    parser.add_argument("--deals", type=int, default=100, help="deals after that, in each session")
    parser.add_argument("--every", type=int, default=1, metavar="N",
                        help="measure only one in N of those")
    parser.add_argument("--repeats", type=int, default=6, help="how often each is played on")
    parser.add_argument("--seed", type=int, default=1)
    add_strategy_options(parser, solve=False)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--save", type=Path, metavar="FILE", help="save every deal as JSON")
    args = parser.parse_args()
    if args.sessions < 2 or args.deals < 1 or args.repeats < 1 or args.learn < 0:
        parser.error("needs at least 2 sessions, 1 deal and 1 repeat")
    if args.every < 1 or args.deals < args.every:
        parser.error("--every must be from 1 to the number of deals")
    if bool(args.opponent) + bool(args.set) + args.attack != 1:
        parser.error("choose one of --opponent, --set and --attack")
    if args.save:
        check_file(args.save)
    strategy = make_strategy(args)
    prior = load_prior(strategy, strategy_label(args))
    warm_up()
    names = [habit for habit in HABITS if HABITS[habit]] if args.attack else (
        args.opponent or list(SETS[args.set]))
    people = SETS[args.set or "practice"]
    players = ("solving", "both") if args.attack else args.players
    jobs = [(name, i) for i in range(args.sessions) for name in names]

    def job(number):
        name, index = jobs[number]
        if args.attack:
            return attack_session(strategy, prior, name, args.learn, args.deals, args.seed, index)
        return play_session(
            strategy, prior, lambda: (people[name].meet(f"{name}-{args.seed}-{index}")
                                      if name in people else PRACTICE[name](strategy, 0)),
            args.learn, args.deals, args.repeats, args.seed, index, players, every=args.every)

    played = dict(zip(jobs, run_parallel(job, len(jobs), args.workers)))
    results = {name: {player: np.array([played[name, i][row] for i in range(args.sessions)])
                      for row, player in enumerate(players)} for name in names}
    print((attack_report if args.attack else report)(results))
    if args.save:
        args.save.write_text(json.dumps({
            "commit": commit(), "strategy_sha256": strategy.checksums(), "seed": args.seed,
            **strategy_details(args), "attack": args.attack, "learn": args.learn,
            "every": args.every, "repeats": args.repeats, "chips_by_session_and_deal": {
                name: {player: rows.round(3).tolist() for player, rows in chosen.items()}
                for name, chosen in results.items()}}) + "\n")


if __name__ == "__main__":
    main()

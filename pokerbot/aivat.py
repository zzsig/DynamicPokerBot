"""Take most of the luck out of hands that the bot has finished, so that fewer of them are needed.

`luck.py` takes out the luck of the board cards. This removes much more, because it also uses how the
bot plays. It is a form of AIVAT (Burch and others, 2018, https://arxiv.org/abs/1612.06915), the method
that the well-known matches between poker programs were scored with. Three kinds of luck go:

- Which hand the bot had. The other player never knew it, so the same betting could have happened
  with every hand that the bot plays this way. A showdown counts as the average over all of them,
  each weighed by how likely the bot is to have it.
- What the bot picked where it mixes its play. What it picked is compared with the average of all
  its choices.
- Which cards came on the board.

For the last two, a rough guess says what a situation is worth. Each time chance decides, the guess
after it is compared with the average guess over everything that could have happened. That average
difference is exactly zero, whatever the guess, so a bad guess removes less luck but does not make the
result unfair. The other player's cards must be known in every hand, also after a fold. What stays in
is the luck of the cards they were dealt and of their choices.

`python -m pokerbot.aivat FOLDER` works out `WEIGHTS` again from hands of the strategy against itself.
"""

import argparse
import os
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy as np

from pokerbot.adaptive import AdaptiveBot
from pokerbot.boards import HOLDS, combo_index, hand_values
from pokerbot.cards import COMBOS, DECK, preflop_class
from pokerbot.cli import open_trained
from pokerbot.match import run_parallel
from pokerbot.opponents import GtoBot
from pokerbot.pushfold import CLASS_INDEX, _tables
from pokerbot.search import SearchStrategy, views
from pokerbot.table import (
    BIG_BLIND, SMALL_BLIND, STREETS, BoardDealt, Hand, PlayerActed, View)

FLOP_RUNOUTS = 60  # turn and river cards tried on the flop, where there are about 1,000 pairs
# A shift of the bot's play away from its strategy that is too small to matter.
LEAST_TRUST = 0.001

# The bot's choices are named by what it did.
PARTS = tuple(f"{street} {what}" for street in STREETS for what in ("cards", "fold", "stay", "raise")
              if (street, what) != ("preflop", "cards"))
# How much each part of the guess counts. Any numbers are fair; these remove the most luck when the
# strategy for 200 big blinds plays itself.
WEIGHTS = np.array([0.84, 1.25, 1.12,  # before the flop
                    2.64, 0.51, 1.26, 1.05,
                    1.93, 1.01, 1.01, 1.08,
                    1.40, 1.08, 0.90, 0.89])


@dataclass(frozen=True, slots=True)
class Score:
    chips: float  # won in the hand
    average: float  # the same, averaged over the hands that the bot can have
    parts: np.ndarray  # the luck in each of `PARTS`, which is zero on average
    # How likely the bot was to bet this way, over all the hands it could have been dealt.
    reach: float = 1.0

    def fair(self, weights: np.ndarray | None = None) -> float:
        return self.average - float(self.parts @ (WEIGHTS if weights is None else weights))


@lru_cache(maxsize=1)
def _starting_hands() -> np.ndarray:
    """The place of each of COMBOS' starting hand in the tables of `pushfold`."""
    return np.array([CLASS_INDEX[preflop_class(combo)] for combo in COMBOS])


def outcomes(theirs, board) -> np.ndarray:
    """The average showdown result of each of COMBOS against `theirs`, from -1 to 1.

    On the flop it tries random cards to come. They must not depend on the real ones.
    """
    rng = Random(repr((theirs, board)))
    if not board:
        names = _starting_hands()
        return _tables()[1][names, names[combo_index(theirs)]]
    used = HOLDS[theirs[0]] | HOLDS[theirs[1]]
    for card in board:
        used = used | HOLDS[card]
    rest = [card for card in DECK if card not in board and card not in theirs]
    if len(board) == 3:
        runouts = [tuple(rng.sample(rest, 2)) for _ in range(FLOP_RUNOUTS)]
    else:
        runouts = [()] if len(board) == 5 else [(card,) for card in rest]
    total, count = np.zeros(len(COMBOS)), np.zeros(len(COMBOS))
    for runout in runouts:
        possible = ~used
        for card in runout:
            possible &= ~HOLDS[card]
        hands = np.flatnonzero(possible)
        *ours, other = hand_values((*board, *runout), [*hands, combo_index(theirs)])
        total[hands] += np.sign(np.array(ours) - other)
        count[hands] += 1
    return total / np.maximum(count, 1)


def chances(bot, view: View, hands: np.ndarray) -> dict:
    """The bot's chance of each action with each of COMBOS, worked out where `hands` is above zero."""
    strategy = bot.strategy
    shifts = isinstance(bot, AdaptiveBot) and bot.model.trust > LEAST_TRUST
    spot, decisions = strategy.spot(view), {}
    table = np.zeros((len(COMBOS), len(spot.actions)))
    for i in np.flatnonzero(hands):
        group = strategy.card_group(COMBOS[i], view.board)
        if group not in decisions:
            decisions[group] = strategy.decide_for(spot, group)
        decision = decisions[group]
        if shifts:
            decision = bot.adjust(replace(view, hole=COMBOS[i]), decision)
        table[i] = decision.probabilities
    return dict(zip(spot.actions, table.T))


def _guess(strategy, view: View, action, result: float, theirs) -> tuple[str, float]:
    """The part that the bot's action belongs to, and a guess of what the hand is worth after it.

    `result` is the average showdown result of the bot's hands that take this action.
    """
    paid, other = view.contributed[view.seat], view.contributed[1 - view.seat]
    if action.kind == "fold":
        return "fold", -paid
    if action.kind != "raise":
        return "stay", result * min(paid + view.to_call, other)
    # The other player may fold. How often is taken from the strategy, with the cards they had.
    paid += action.raise_to - view.street_bets[view.seat]
    folds = _fold_chance(strategy, view, action, theirs)
    return "raise", folds * other + (1 - folds) * result * paid


def _fold_chance(strategy, view: View, action, theirs) -> float:
    spare = [card for card in DECK if card not in (*theirs, *view.board)]
    holes = [spare[:2], spare[:2]]
    holes[1 - view.seat] = theirs
    hand = Hand([*holes[0], *holes[1], *view.board, *spare[2:7 - len(view.board)]], view.button,
                view.stack)
    for event in view.history:
        if isinstance(event, PlayerActed):
            hand.act(event.action)
    hand.act(action)
    decision = strategy.decide(hand.view())
    return sum(p for a, p in zip(decision.actions, decision.probabilities) if a.kind == "fold")


def score(hand: Hand, bot, seat: int = 0) -> Score:
    """The luck in a finished hand that `bot` played in `seat`.

    `bot` is a `GtoBot`, or an `AdaptiveBot` that has not learned from this hand yet.
    """
    result = _score(hand, bot, seat)
    if not result.reach:
        raise ValueError("The bot never plays a hand this way")
    return result


def as_played_by(other, hand: Hand, played: Score, seat: int = 0) -> tuple[float, float]:
    """What the hand says about another bot in the same seat, without most of the luck, and how
    much it counts.

    The other bot would have bet this way more or less often than the one that played, so the hand
    counts that much more or less. On average over all hands the first number is exactly what the
    other bot wins, as long as the one that played does everything that the other one does at least
    sometimes. Then the second one is 1 on average. It is less if something never happens.
    """
    result = _score(hand, other, seat)
    counts = result.reach / played.reach
    return (result.fair() * counts if counts else 0.0), counts


def _score(hand: Hand, bot, seat: int) -> Score:
    theirs = hand.holes[1 - seat]
    weights = np.ones(len(COMBOS))
    weights[HOLDS[theirs[0]] | HOLDS[theirs[1]]] = 0
    dealt = weights.sum()
    results = outcomes(theirs, ())
    parts = dict.fromkeys(PARTS, 0.0)
    paid = [min(BIG_BLIND, hand.stack)] * 2
    paid[hand.button] = min(SMALL_BLIND, hand.stack)
    # Only for the guess, so the stored strategy will do. Solving again would take much longer.
    strategy = bot.strategy.base if isinstance(bot.strategy, SearchStrategy) else bot.strategy
    reach, all_in, board, played = None, 0.0, (), views(hand.button, hand.stack, hand.history)

    def average(weights):
        return float(weights @ results / weights.sum())

    for event in hand.history:
        if isinstance(event, BoardDealt):
            before, stake = average(weights), min(paid)
            if stake == hand.stack and reach is None:
                reach = weights.sum()  # these cards come whatever the bot can have
            board += event.cards
            for card in event.cards:
                weights[HOLDS[card]] = 0
            results = outcomes(theirs, board)
            luck = (average(weights) - before) * stake
            if stake == hand.stack:
                all_in += luck  # no more choices, so this is exactly what the cards were worth
            else:
                parts[f"{event.street} cards"] += luck
            continue
        view, action = next(played)
        if event.seat == seat:
            options = chances(bot, view, weights)
            if action not in options:
                raise ValueError(f"The bot could not {action} here, only {[*map(str, options)]}")
            if not weights @ options[action]:
                return Score(hand.winnings()[seat], 0.0, np.zeros(len(PARTS)), 0.0)
            for option, chance in options.items():
                taking = weights * chance
                if taking.sum() > 0:
                    what, guess = _guess(strategy, view, option, average(taking), theirs)
                    share = taking.sum() / weights.sum()
                    parts[f"{event.street} {what}"] += guess * ((option == action) - share)
            weights = weights * options[action]
        paid[event.seat] += event.paid
    chips = hand.winnings()[seat]
    mine = chips if hand.folded is not None else average(weights) * min(paid) - all_in
    return Score(chips, mine, np.array([parts[name] for name in PARTS]),
                 float((weights.sum() if reach is None else reach) / dealt))


def fit(scores: list[Score]) -> np.ndarray:
    """The weights that remove the most luck from these hands."""
    parts = np.array([score.parts for score in scores])
    size = np.maximum(np.sqrt((parts ** 2).mean(axis=0)), 1e-9)
    parts = parts / size
    target = np.array([score.average for score in scores])
    # A little is added so that parts that say nearly the same share their weight.
    square = parts.T @ parts + 1e-3 * len(parts) * np.eye(len(PARTS))
    return np.linalg.solve(square, parts.T @ (target - target.mean())) / size


def self_play(strategy, stack: int, seed: int, index: int) -> Score:
    rng = Random(f"aivat-{seed}-{index}")
    hand = Hand.deal(rng, index % 2, stack)
    while not hand.finished:
        hand.act(strategy.decide(hand.view()).pick(rng))
    return score(hand, GtoBot(strategy))


def main():
    parser = argparse.ArgumentParser(prog="pokerbot.aivat", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="a trained strategy")
    parser.add_argument("--stack", type=int, default=200, metavar="BIG_BLINDS")
    parser.add_argument("--hands", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    strategy, stack = open_trained(args.folder), args.stack * BIG_BLIND
    scores = run_parallel(lambda i: self_play(strategy, stack, args.seed, i), args.hands,
                          args.workers)
    half = len(scores) // 2
    weights = fit(scores[:half])
    for name, weight in zip(PARTS, weights):
        print(f"{name:18}{weight:8.3f}")
    chips, fair = (np.std([value(s) for s in scores[half:]]) / BIG_BLIND
                   for value in (lambda s: s.chips, lambda s: s.fair(weights)))
    print(f"On the other half of the hands, one hand swings by {fair:.2f} big blinds instead of "
          f"{chips:.2f}.")


if __name__ == "__main__":
    main()

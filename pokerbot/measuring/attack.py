"""Measure how much the bot can lose to an opponent that knows its strategy.

This is local best response (Lisy and Bowling, 2017, https://arxiv.org/abs/1612.07547). The
attacker knows the bot's exact action probabilities, so it can work out how likely each
possible hand is from the bot's actions. It then picks the action that earns most if both
players only check and call afterwards. It is not a perfect attacker, so what it wins is a
lower bound on what the bot can lose. It is a measuring tool, not a part of the bot.
"""

import math
from itertools import combinations
from random import Random

import numpy as np

from pokerbot.game.boards import HOLDS, hand_values
from pokerbot.game.cards import COMBOS, DECK, hand_value
from pokerbot.game.table import BOARD_SIZE, FOLD, STACK, STREETS, Action, Hand, PlayerActed, View
from pokerbot.measuring.match import Result, summarize
from pokerbot.shared.parallel import run_parallel
from pokerbot.solving.search import views

SAMPLED_BOARDS = 60
# Extra raise sizes, as shares of the pot, that the bot's strategy has no exact row for.
UNKNOWN_SIZES = (0.25, 0.75, 1.25, 3.0)


class Attacker:
    """Plays one hand at a time against `strategy`."""

    def __init__(self, strategy, first_street: str = "preflop", unknown_sizes: bool = False):
        self.strategy = strategy
        self.first_street = STREETS.index(first_street)
        self.unknown_sizes = unknown_sizes

    def new_hand(self):
        self.weights = None
        self.seen = 0
        self._outcomes = {}
        self._groups = {}

    def act(self, view: View, rng: Random) -> Action:
        if STREETS.index(view.street) < self.first_street:
            return view.passive
        self._update(view.seat, view.button, view.hole, view.history, view.stack)
        outcomes = self._showdown(view.hole, view.board, rng)
        mine, theirs = view.contributed[view.seat], view.contributed[1 - view.seat]
        weights = self.weights / self.weights.sum()
        ahead = float(weights @ outcomes)
        best = view.passive
        best_value = ahead * min(mine + view.to_call, theirs)
        if view.to_call and -mine > best_value:
            best, best_value = FOLD, -mine
        for action in self._raises(view):
            total = mine + action.raise_to - view.street_bets[view.seat]
            folds = self._chances(view_after(view, action), FOLD)
            value = float(weights @ (folds * theirs + (1 - folds) * outcomes * total))
            if value > best_value:
                best, best_value = action, value
        return best

    def expected_showdown(self, hand: Hand, seat: int, board, rng: Random) -> float:
        """The attacker's average showdown winnings over every hand the bot could hold.

        The bot's cards are random given its actions, with chances the attacker knows exactly,
        so averaging over them removes luck without changing the average result.
        """
        end = len(hand.history)
        if len(board) < 5:  # all in early: ignore the board cards dealt after the betting
            end = next(i for i, event in enumerate(hand.history)
                       if not isinstance(event, PlayerActed)
                       and BOARD_SIZE[event.street] > len(board))
        self._update(seat, hand.button, hand.holes[seat], tuple(hand.history[:end]),
                     hand.stack)
        # New boards: the ones that shaped the attacker's choices would flatter those choices.
        outcomes = average_outcomes(hand.holes[seat], board, self.weights > 0, rng)
        return float(self.weights @ outcomes / self.weights.sum()) * min(hand.contributed)

    def _raises(self, view: View) -> list[Action]:
        if not view.can_raise:
            return []
        actions = [a for a in self.strategy.spot(view).actions if a.kind == "raise"]
        if self.unknown_sizes:
            pot = view.pot + view.to_call
            bet = max(view.street_bets)
            actions += [view.raise_to(bet + round(size * pot)) for size in UNKNOWN_SIZES]
            actions.append(view.raise_to(view.max_raise_to))
        return list(dict.fromkeys(actions))

    def _update(self, seat, button, hole, history, stack) -> None:
        """Reweight the bot's possible hands by the actions it has taken since last time."""
        if self.weights is None:
            self.weights = np.ones(len(COMBOS))
            self._remove(hole)
        if self.seen == len(history):
            return
        played = views(button, stack, history)
        for i, event in enumerate(history):
            if isinstance(event, PlayerActed):
                view, action = next(played)
                if i >= self.seen and event.seat != seat:
                    self.weights = self.weights * self._chances(view, action)
            elif i >= self.seen:
                self._remove(event.cards)
        self.seen = len(history)
        if not self.weights.sum() > 0:
            raise RuntimeError("The bot took an action its strategy never takes")

    def _remove(self, cards) -> None:
        for card in cards:
            self.weights[HOLDS[card]] = 0.0

    def _chances(self, view: View, action: Action) -> np.ndarray:
        """The chance that the bot takes `action` at `view`, with each possible hand."""
        spot, groups = self.strategy.spot(view), self._card_groups(view.board)
        chances, by_group = np.zeros(len(COMBOS)), {}
        for i in np.flatnonzero(self.weights):
            group = groups[i]
            if group not in by_group:
                by_group[group] = self.strategy.decide_for(spot, group).probability(action)
            chances[i] = by_group[group]
        return chances

    def _card_groups(self, board) -> dict:
        if board not in self._groups:
            self._groups[board] = {int(i): self.strategy.card_group(COMBOS[i], board)
                                   for i in np.flatnonzero(self.weights)}
        return self._groups[board]

    def _showdown(self, hole, board, rng: Random) -> np.ndarray:
        """The average outcomes used for every choice on this board."""
        if board not in self._outcomes:
            self._outcomes[board] = average_outcomes(hole, board, self.weights > 0, rng)
        return self._outcomes[board]


def view_after(view: View, action: Action) -> View:
    """What the other player sees after this raise. Their cards are made up."""
    other = 1 - view.seat
    steps = PlayerActed(view.seat, view.street, action, 0), PlayerActed(other, view.street, FOLD, 0)
    *_, (answer, _) = views(view.button, view.stack, (*view.history, *steps))
    return answer


def average_outcomes(hole, board, possible: np.ndarray, rng: Random) -> np.ndarray:
    """The average result of `hole` (1 win, 0 tie, -1 loss) against each `possible` hand of COMBOS.

    With more than one card to come it tries random ones.
    """
    rest = [card for card in DECK if card not in hole + board]
    missing = 5 - len(board)
    runouts = (list(combinations(rest, missing)) if missing <= 1
               else [tuple(rng.sample(rest, missing)) for _ in range(SAMPLED_BOARDS)])
    total, count = np.zeros(len(COMBOS)), np.zeros(len(COMBOS))
    for runout in runouts:
        alive = possible.copy()
        for card in runout:
            alive &= ~HOLDS[card]
        indexes, full = np.flatnonzero(alive), board + runout
        total[indexes] += np.sign(hand_value(hole + full) - hand_values(full, indexes))
        count[indexes] += 1
    return total / np.maximum(count, 1)


def attack_hand(attacker: Attacker, seed: int, index: int, stack: int = STACK) -> float:
    """The attacker's winnings in one hand, in chips. It has the button on even hands."""
    rng = Random(f"attack-{seed}-{index}")
    deal, play = Random(rng.random()), Random(rng.random())
    seat, bot_seat = 0, 1
    hand = Hand.deal(deal, button=index % 2, stack=stack)
    attacker.new_hand()
    board = hand.board
    while not hand.finished:
        view, board = hand.view(), hand.board
        if hand.actor == bot_seat:
            hand.act(attacker.strategy.decide(view).pick(play))
        else:
            hand.act(attacker.act(view, play))
    if hand.folded is not None:
        return float(hand.winnings()[seat])
    return attacker.expected_showdown(hand, seat, board, play)


def measure(attacker: Attacker, hands: int, seed: int = 1, workers: int = 1,
            stack: int = STACK) -> tuple[Result, list[float]]:
    """The attacker's win rate, and its average winnings in each pair of hands in chips.

    A pair is one hand from each position.
    """
    results = run_parallel(lambda i: attack_hand(attacker, seed, i, stack), hands - hands % 2,
                           workers)
    pairs = [math.fsum(pair) / 2 for pair in zip(results[::2], results[1::2])]
    return summarize(pairs, hands_per_sample=2), pairs

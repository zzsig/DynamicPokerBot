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

import eval7
import numpy as np

from pokerbot.cards import COMBOS, DECK, EVAL7, hand_value
from pokerbot.match import Result, run_parallel, summarize
from pokerbot.table import BOARD_SIZE, FOLD, STREETS, Action, Hand, PlayerActed, View

_COMBO_CARDS = [(EVAL7[a], EVAL7[b]) for a, b in COMBOS]
_HOLDS = {card: np.array([card in combo for combo in COMBOS]) for card in DECK}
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
        self._update(view.seat, view.button, view.hole, view.history)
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
            folds = self._fold_chances(view, action)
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
        self._update(seat, hand.button, hand.holes[seat], tuple(hand.history[:end]))
        # New boards: the ones that shaped the attacker's choices would flatter those choices.
        outcomes = self._average_outcomes(hand.holes[seat], board, rng)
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

    def _update(self, seat, button, hole, history) -> None:
        """Reweight the bot's possible hands by the actions it has taken since last time."""
        if self.weights is None:
            self.weights = np.ones(len(COMBOS))
            self._remove(hole)
        if self.seen == len(history):
            return
        mirror = _Mirror(seat, button, hole, history)
        for i, event in enumerate(history):
            if i >= self.seen:
                if not isinstance(event, PlayerActed):
                    self._remove(event.cards)
                elif event.seat != seat:
                    self.weights = self.weights * self._chances(
                        mirror.hand.view(), lambda decision: decision.probability(event.action))
            mirror.step(event)
        self.seen = len(history)
        if not self.weights.sum() > 0:
            raise RuntimeError("The bot took an action its strategy never takes")

    def _remove(self, cards) -> None:
        for card in cards:
            self.weights[_HOLDS[card]] = 0.0

    def _chances(self, view: View, measure) -> np.ndarray:
        """`measure(decision)` for the bot's decision at `view` with each possible hand."""
        spot = self.strategy.spot(view)
        groups = self._card_groups(view.board)
        chances = np.zeros(len(COMBOS))
        by_group = {}
        for i in np.flatnonzero(self.weights):
            group = groups[i]
            if group not in by_group:
                by_group[group] = measure(self.strategy.decide_for(spot, group))
            chances[i] = by_group[group]
        return chances

    def _card_groups(self, board) -> dict:
        if board not in self._groups:
            self._groups[board] = {int(i): self.strategy.card_group(COMBOS[i], board)
                                   for i in np.flatnonzero(self.weights)}
        return self._groups[board]

    def _fold_chances(self, view: View, action: Action) -> np.ndarray:
        mirror = _Mirror(view.seat, view.button, view.hole, view.history)
        for event in view.history:
            mirror.step(event)
        mirror.hand.act(action)
        return self._chances(mirror.hand.view(), lambda decision: decision.probability(FOLD))

    def _showdown(self, hole, board, rng: Random) -> np.ndarray:
        """The average outcomes used for every choice on this board."""
        if board not in self._outcomes:
            self._outcomes[board] = self._average_outcomes(hole, board, rng)
        return self._outcomes[board]

    def _average_outcomes(self, hole, board, rng: Random) -> np.ndarray:
        """Average result (1 win, 0 tie, -1 loss) against each possible hand."""
        rest = [card for card in DECK if card not in hole + board]
        missing = 5 - len(board)
        if missing <= 1:
            runouts = list(combinations(rest, missing))
        else:
            runouts = [tuple(rng.sample(rest, missing)) for _ in range(SAMPLED_BOARDS)]
        total, count = np.zeros(len(COMBOS)), np.zeros(len(COMBOS))
        possible = self.weights > 0
        for runout in runouts:
            alive = possible.copy()
            for card in runout:
                alive &= ~_HOLDS[card]
            indexes = np.flatnonzero(alive)
            full = board + runout
            mine = hand_value(hole + full)
            theirs = _values(indexes, full)
            total[indexes] += np.sign(mine - theirs)
            count[indexes] += 1
        return total / np.maximum(count, 1)


def _values(indexes, board) -> np.ndarray:
    shared = [EVAL7[card] for card in board]
    return np.array([eval7.evaluate([*_COMBO_CARDS[i], *shared]) for i in indexes],
                    dtype=np.int64)


class _Mirror:
    """Replays the public actions, to see each decision from the bot's side.

    The attacker does not know the bot's cards or the cards still to come. Stand-ins fill those
    places, and nothing reads them: the strategy is asked about each card group separately.
    """

    def __init__(self, seat, button, hole, history):
        board = tuple(card for event in history if not isinstance(event, PlayerActed)
                      for card in event.cards)
        spare = [card for card in DECK if card not in hole + board]
        holes = [hole, tuple(spare[:2])] if seat == 0 else [tuple(spare[:2]), hole]
        self.hand = Hand([*holes[0], *holes[1], *board, *spare[2:7 - len(board)]], button)

    def step(self, event) -> None:
        if isinstance(event, PlayerActed):
            self.hand.act(event.action)


def attack_hand(attacker: Attacker, seed: int, index: int) -> float:
    """The attacker's winnings in one hand, in chips. It has the button on even hands."""
    rng = Random(f"attack-{seed}-{index}")
    deal, play = Random(rng.random()), Random(rng.random())
    seat, bot_seat = 0, 1
    hand = Hand.deal(deal, button=index % 2)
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


def measure(attacker: Attacker, hands: int, seed: int = 1,
            workers: int = 1) -> tuple[Result, list[float]]:
    """The attacker's win rate, and its average winnings in each pair of hands in chips.

    A pair is one hand from each position.
    """
    results = run_parallel(lambda i: attack_hand(attacker, seed, i), hands - hands % 2, workers)
    pairs = [math.fsum(pair) / 2 for pair in zip(results[::2], results[1::2])]
    return summarize(pairs, hands_per_sample=2), pairs

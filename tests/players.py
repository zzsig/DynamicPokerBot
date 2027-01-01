"""Players, hands and situations that several tests use."""

from random import Random

import numpy as np

from pokerbot.adapting.leak_model import LeakModel
from pokerbot.adapting.opponent_model import OpponentModel
from pokerbot.adapting.player_types import (
    LEAKS, NEAR_BASELINE, SAMPLES, SPOTS, hand_steps, kind_of, player_types, spot_of,
)
from pokerbot.adapting.rates import LOOSENESS, Prior, legal_mask, normalize
from pokerbot.game.boards import board_table, combo_index
from pokerbot.game.cards import COMBOS
from pokerbot.game.public import PublicState, record_hand
from pokerbot.game.table import FOLD, STACK, Action, Hand
from pokerbot.measuring.match import play_hand

SITUATIONS = [
    "preflop blind", "preflop free", "preflop bet large", "preflop bet all-in",
    "flop free after calling", "flop bet medium", "river bet small"]
EVEN = np.ones(len(COMBOS)) / len(COMBOS)


def make_prior(fold=0.4, up=0.2):
    rates = {}
    for name in SITUATIONS:
        rates[name] = normalize(np.array([fold, 1 - fold - up, up]), legal_mask(name))
    return Prior(rates, np.zeros((len(LOOSENESS), len(LOOSENESS))), "test")


class Fixed:
    """Folds, checks or calls, and raises to three times the bet at fixed rates."""

    def __init__(self, fold, up):
        self.fold, self.up = fold, up

    def new_hand(self):
        pass

    def act(self, view, rng):
        draw = rng.random()
        if view.can_raise and draw < self.up:
            return view.raise_to(3 * max(view.street_bets) or 200)
        return FOLD if view.to_call and draw < self.up + self.fold else view.passive


def hands_against(opponent, count, seed=1, me=None):
    """Records of finished hands, seen from seat 0."""
    me = me or Fixed(0.1, 0.4)
    for number in range(count):
        rng = Random(f"{seed}-{number}")
        hand = Hand.deal(rng, number % 2)
        play_hand(hand, (me, opponent), (rng, rng))
        yield record_hand(hand, 0)


def play(*actions, cards="As Ah 7s 2h Kc 8d 9h Js 3c", button=1, stack=STACK):
    hand = Hand(cards.split(), button, stack)
    for action in actions:
        hand.act(action)
    return hand


def raise_to(amount):
    return Action("raise", amount)


def state_after(hand):
    state = PublicState(hand.button, hand.stack)
    for event in hand.history:
        state.apply(event)
    return state


RIVER = ("2c", "7d", "9h", "Js", "3c")
ON_RIVER = board_table(RIVER).possible / board_table(RIVER).possible.sum()  # every hand that is left


def river(bet=0, paid=600):
    """Seat 1 acts on the river, after a bet of seat 0 or with a free check."""
    state = PublicState(0)
    state.street, state.board = "river", RIVER
    state.bets, state.paid = [0, 0], [paid, paid]
    return state.after_raise(0, bet) if bet else state


def raised():
    """Seat 1 answers a raise before the flop."""
    return PublicState(0).after_raise(0, 300)


def learned(opponent, hands, seed=1, prior=None) -> OpponentModel:
    model = OpponentModel(prior or make_prior())
    for record in hands_against(opponent, hands, seed):
        model.learn(record)
    return model


def leaks_of(opponent, hands, seed=1):
    model = LeakModel(make_prior())
    for record in hands_against(opponent, hands, seed):
        model.learn(record, model.read_record(record).decisions)
    return model


TYPES = player_types(make_prior()).names[:-1]


class OfType:
    """A person of one type: one set of habits for each spot, picked by `seed`.

    The type near the baseline is played without a leak, by one of the strong strategies.
    """

    def __init__(self, name, seed, strategy=0):
        self.types, self.strategy = player_types(make_prior()), strategy
        rng = Random(f"person-{seed}")
        self.row = self.types.names.index(name)
        self.habits = {spot: rng.randrange(SAMPLES) for spot in SPOTS}

    def new_hand(self):
        pass

    def act(self, view, rng):
        state = state_after(view)
        kind, size = kind_of(state, view.seat)
        step, can_raise = hand_steps(view.board)[combo_index(view.hole)], state.can_raise(view.seat)
        if self.row == len(TYPES):
            chances = self.types.near_rules(kind, size, can_raise)[:, self.strategy * LEAKS, step]
        else:
            chances = self.types.rules(kind, size, can_raise)[
                :, self.row, self.habits[spot_of(kind)], step]
        action = rng.choices(range(3), chances)[0]
        if action == 2:
            if view.street == "preflop":
                return view.raise_to(3 * max(view.street_bets))
            chances = self.types.bet_sizes(kind, size)[self.row, step]
            share = rng.choices((0.33, 0.55, 0.9, 1.5), chances)[0]
            return view.raise_to(max(view.street_bets) + round(share * (view.pot + view.to_call)))
        return FOLD if action == 0 else view.passive


class OneSize(OfType):
    """Someone who makes every bet and raise after the flop with the same share of the pot."""

    def __init__(self, name, seed, share, strategy=0):
        super().__init__(name, seed, strategy)
        self.share = share

    def act(self, view, rng):
        action = super().act(view, rng)
        if action.kind != "raise" or view.street == "preflop":
            return action
        return view.raise_to(max(view.street_bets) + round(self.share * (view.pot + view.to_call)))


class Caller(OfType):
    """A strong player who calls with most of the hands that they should fold."""

    def act(self, view, rng):
        action = super().act(view, rng)
        return view.passive if action == FOLD and rng.random() < 0.8 else action


class Stranger(OfType):
    """A strong player whom the bot doesn't know, with larger raises and bets."""

    def __init__(self, seed):
        super().__init__(NEAR_BASELINE, seed)
        self.own = {spot: number % 4 for number, spot in enumerate(SPOTS)}

    def act(self, view, rng):
        state = state_after(view)
        self.strategy = self.own[spot_of(kind_of(state, view.seat)[0])]
        action = super().act(view, rng)
        if action.kind != "raise":
            return action
        if view.street == "preflop":
            return view.raise_to(round(4.5 * max(view.street_bets)))
        return view.raise_to(max(view.street_bets) + round(1.5 * (view.pot + view.to_call)))


class Limper(OfType):
    """A strong player who often calls on the button with hands that others raise."""

    def act(self, view, rng):
        action = super().act(view, rng)
        first = view.street == "preflop" and view.pot == 150  # only the blinds
        return view.passive if first and action.kind == "raise" and rng.random() < 0.6 else action


class Passive(OfType):
    """A strong player who checks or calls instead of most of the raises that they should make."""

    def act(self, view, rng):
        action = super().act(view, rng)
        return view.passive if action.kind == "raise" and rng.random() < 0.6 else action


class OnlyInSmallPots(OfType):
    """Someone with a habit in pots of at most `limit`, who otherwise plays like a strong player."""

    def __init__(self, habit, limit, seed):
        super().__init__(NEAR_BASELINE, seed)
        self.habit, self.limit = habit(NEAR_BASELINE, seed), limit

    def act(self, view, rng):
        small = view.pot + view.to_call <= self.limit
        return self.habit.act(view, rng) if small else super().act(view, rng)

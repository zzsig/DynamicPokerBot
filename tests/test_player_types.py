import copy
from random import Random

import numpy as np
import pytest

from pokerbot.match import play_hand
from pokerbot.opponents import OPPONENTS
from pokerbot.player_types import (
    BET, BET_AGAIN, BLIND, FREE, KEEPS_ON, LEADS, LIMPED, NEAR_BASELINE, ODD_ONE, RAISED, RERAISED,
    SAMPLES, SPOTS, STABS, STEPS, TYPES, PlayerTypes, player_types, spot_of)
from pokerbot.public import FOLD_, PASSIVE_, RAISE_, price, walk
from pokerbot.table import STREETS, Hand, PlayerActed
from test_opponent_model import make_prior


def situations_in_play(hands=300):
    """Every (situation, price) that random players get into."""
    met, players = set(), (OPPONENTS["random"](), OPPONENTS["maniac"]())
    for number in range(hands):
        rng = Random(number)
        hand = Hand.deal(rng, number % 2)
        play_hand(hand, players, (rng, rng))
        met |= {(state.situation(event.seat), round(price(state, event.seat), 1))
                for state, event in walk(hand.history, hand.button)
                if isinstance(event, PlayerActed)}
    return met


@pytest.mark.parametrize("situation, spot", [
    ("preflop blind", BLIND), ("preflop free", LIMPED), ("preflop bet medium", RAISED),
    ("preflop limped, bet large", RAISED), ("preflop raised all-in", RERAISED),
    ("flop free after raising", LEADS), ("turn free after raising", KEEPS_ON),
    ("river free after raising", KEEPS_ON), ("flop free after calling", STABS),
    ("river free after no raise", STABS), ("flop bet small", BET), ("river bet all-in", BET),
    ("turn raised large", BET_AGAIN)])
def test_every_situation_belongs_to_a_spot(situation, spot):
    assert spot_of(situation) == spot


def test_every_type_has_sensible_habits_in_every_spot():
    for habits in TYPES.values():
        assert set(habits) == set(SPOTS)
        for spot, ranges in habits.items():
            assert len(ranges) == (2 if spot in FREE else 3)
            assert all(0 <= low <= high for low, high in ranges) and ranges[-1][1] <= 1
    assert ODD_ONE in TYPES and NEAR_BASELINE not in TYPES


def test_all_types_only_do_what_is_legal():
    types, met = PlayerTypes(make_prior()), situations_in_play()
    assert {spot_of(situation) for situation, _ in met} == set(SPOTS)
    for situation, cost in met:
        rules = types.rules(situation, cost)
        assert rules.shape == (3, len(TYPES), SAMPLES, STEPS)
        assert rules.min() >= 0 and rules.sum(axis=0) == pytest.approx(1, abs=1e-5)
        near = types.near_rates(situation)
        assert near.min() >= 0 and near.sum(axis=1) == pytest.approx(1)
        legal = {FOLD_: " free" not in situation, PASSIVE_: True, RAISE_: "all-in" not in situation}
        for action, allowed in legal.items():
            assert ((rules[action] > 0) == allowed).all()
            assert ((near[:, action] > 0) == allowed).all()


def average(situation, cost=0.3):
    """How often each type folds and raises if it may hold any hand."""
    rules = PlayerTypes(make_prior()).rules(situation, cost).mean(axis=(2, 3))
    return ({name: float(value) for name, value in zip(TYPES, rules[action])}
            for action in (FOLD_, RAISE_))


@pytest.mark.parametrize("situation", ["preflop bet medium", "flop bet medium", "river bet large"])
def test_the_names_fit_how_the_types_answer_a_bet(situation):
    folds, raises = average(situation)
    del folds[ODD_ONE], raises[ODD_ONE]
    assert folds["calls too much"] == min(folds.values())
    assert folds["folds too much"] == max(folds.values())
    assert raises["bets and bluffs too much"] == max(raises.values())


def test_the_names_fit_how_the_types_bet():
    (_, first), (_, later) = (average(f"{street} free after raising", 0.0)
                              for street in ("flop", "turn"))
    drop = {name: first[name] - later[name] for name in TYPES}
    assert drop["bets once, then gives up"] == max(drop.values()) > 0.3
    assert later["bets and bluffs too much"] == max(
        later[name] for name in TYPES if name != ODD_ONE)


def test_a_higher_price_never_makes_a_type_fold_less():
    types = PlayerTypes(make_prior())
    cheap, dear = (types.rules("river bet medium", cost)[FOLD_] for cost in (0.15, 0.4))
    assert (dear >= cheap - 1e-6).all() and dear.mean() > cheap.mean() + 0.02


def test_the_types_need_better_hands_on_later_streets():
    flop, turn, river = (list(average(f"{street} bet medium"))[0] for street in STREETS[1:])
    # That is on average, before anything is known about them. A single player need not.
    assert all(flop[name] < turn[name] < river[name] for name in TYPES)


def test_people_sometimes_fold_great_hands_and_call_with_nothing():
    types = PlayerTypes(make_prior())
    folds, _, raises = types.rules("flop bet medium", 0.3)
    folds = (folds / (1 - raises)).mean(axis=1)  # among the hands that do not raise
    for name, row in zip(TYPES, folds):
        assert 0.04 < row[-1] < 0.12, name
        assert 0.85 < row[0] < 0.96 or name in ("calls too much", ODD_ONE), name


def test_half_of_the_players_near_the_baseline_have_no_leak():
    prior = make_prior()
    for situation in ("preflop blind", "flop bet medium"):
        rates = PlayerTypes(prior).near_rates(situation)
        same = np.isclose(rates, prior.rates(situation)).all(axis=1)
        assert same.mean() == 0.5
        assert rates[~same, FOLD_].min() < prior.rates(situation)[FOLD_] < rates[:, FOLD_].max()


def test_types_are_shared_and_always_the_same():
    prior = make_prior()
    types = player_types(prior)
    assert player_types(prior) is types and copy.deepcopy(types) is types
    assert (PlayerTypes(prior).rules("flop bet small", 0.2) == types.rules("flop bet small", 0.2)).all()

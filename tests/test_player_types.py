import copy
from random import Random

import numpy as np
import pytest

from pokerbot.match import play_hand
from pokerbot.opponents import OPPONENTS
from pokerbot.player_types import (
    BET, BET_AGAIN, BLIND, FOLDS, FREE, HELD, KEEPS_ON, LEADS, LIMPED, MOST_BLUFFS, NEAR_BASELINE,
    RAISED, RAISES, RERAISED, SAMPLES, SIZES, SPOTS, STABS, STEPS, TYPES, PlayerTypes, player_types,
    size_step, spot_of)
from pokerbot.public import FOLD_, PASSIVE_, RAISE_, price, walk
from pokerbot.table import Hand, PlayerActed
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
    assert sum(TYPES.values()) == pytest.approx(100, abs=2) and NEAR_BASELINE not in TYPES
    assert {spot for spot, _ in RAISES} == set(HELD) == set(MOST_BLUFFS) == set(SPOTS)
    assert {spot for spot, _ in FOLDS} == {*SIZES, BLIND} == set(SPOTS) - set(FREE)
    for spread, *percent in (*RAISES.values(), *FOLDS.values()):
        assert 0.2 < spread < 1.5 and len(percent) == len(TYPES)
        assert all(0 <= value <= 100 for value in percent)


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


def average(situation, size=None):
    """How often each type folds and raises with the hands that people hold there.

    `size` is what a call costs as a share of the pot before it, by default the usual share there.
    """
    spot = spot_of(situation)
    if size is None:
        size = 2 ** SIZES[spot][0] if spot in SIZES else 0
    held = np.diff(np.linspace(0, 1, STEPS + 1) ** HELD[spot])
    rules = PlayerTypes(make_prior()).rules(situation, size / (1 + 2 * size)).mean(axis=2) @ held
    return ({name: float(value) for name, value in zip(TYPES, rules[action])}
            for action in (FOLD_, RAISE_))


@pytest.mark.parametrize("situation", [
    "preflop free", "preflop bet medium", "preflop raised medium", "flop free after raising",
    "turn free after raising", "river free after calling", "flop bet medium", "turn bet medium",
    "river bet medium", "flop raised medium"])
def test_types_act_as_often_as_real_people(situation):
    spot, street = spot_of(situation), situation.split()[0]
    folds, raises = average(situation)
    _, *counted = RAISES[spot, street]
    assert list(raises.values()) == pytest.approx([value / 100 for value in counted], abs=0.07)
    if spot not in FREE:
        _, *counted = FOLDS[spot, street]
        assert list(folds.values()) == pytest.approx([value / 100 for value in counted], abs=0.07)


def test_types_open_as_often_as_real_people():
    folds, raises = average("preflop blind")
    for i, name in enumerate(TYPES, 1):
        up, rest = RAISES[BLIND, "preflop"][i] / 100, FOLDS[BLIND, "preflop"][i] / 100
        assert raises[name] == pytest.approx(up, abs=0.1) or name == "raises nearly every hand"
        assert folds[name] == pytest.approx((1 - up) * rest, abs=0.12)
    assert raises["raises nearly every hand"] == max(raises.values())


@pytest.mark.parametrize("situation, counted", [
    # Folds and raises in %, by the price of a call as a share of the pot, of 1,064,120 real hands.
    ("flop bet medium", {0.26: (32, 20), 0.5: (46, 14), 1.0: (57, 9), 1.62: (72, 6), 5.76: (80, 4)}),
    ("turn bet medium", {0.26: (20, 18), 0.5: (45, 9), 0.99: (58, 7), 1.63: (73, 3), 4.96: (76, 2)}),
    ("river bet medium", {0.26: (34, 14), 0.49: (52, 9), 0.99: (66, 6), 1.66: (79, 3), 6.3: (83, 1)}),
    ("flop raised medium", {0.28: (30, 16), 0.48: (40, 13), 0.99: (55, 10), 5.16: (58, 1)}),
    ("preflop bet medium", {0.5: (40, 18), 1.0: (49, 15), 1.5: (58, 9), 3.55: (72, 6)}),
    ("preflop limped, bet medium", {1.0: (24, 5), 1.5: (38, 5), 2.1: (49, 4)}),
    ("preflop raised medium", {1.0: (45, 7), 1.45: (50, 8), 15.7: (82, 3)})])
def test_types_react_to_sizes_as_real_people_do(situation, counted):
    share = np.array(list(TYPES.values())) / sum(TYPES.values())
    for size, (folds, raises) in counted.items():
        ours = [100 * share @ list(rates.values()) for rates in average(situation, size)]
        assert ours[0] == pytest.approx(folds, abs=11) and ours[1] == pytest.approx(raises, abs=5), size


def test_the_names_fit_how_the_types_play():
    (first_folds, _), (folds, raises), (_, opens), (_, leads) = (
        average(situation) for situation in (
            "preflop bet medium", "flop bet medium", "preflop blind", "turn free after calling"))
    assert first_folds["calls too much"] == min(first_folds.values())
    assert folds["folds too much"] == max(folds.values())
    assert folds["raises often and rarely folds"] < np.mean(list(folds.values()))
    assert raises["checks and calls, but rarely raises"] < np.mean(list(raises.values()))
    assert opens["calls nearly everything before the flop"] == min(opens.values())
    assert leads["only calls at first, then bets"] == max(leads.values())


@pytest.mark.parametrize("situation, action, table", [
    ("flop bet medium", FOLD_, FOLDS), ("turn bet medium", FOLD_, FOLDS),
    ("flop free after calling", RAISE_, RAISES), ("preflop bet medium", RAISE_, RAISES)])
def test_people_of_a_type_differ_as_much_as_counted(situation, action, table):
    spot, street = spot_of(situation), situation.split()[0]
    size = 2 ** SIZES[spot][0] if spot in SIZES else 0
    held = np.diff(np.linspace(0, 1, STEPS + 1) ** HELD[spot])
    rates = PlayerTypes(make_prior()).rules(situation, size / (1 + 2 * size))[action] @ held
    odds = np.sort(np.log(rates / (1 - rates)), axis=1)
    spread = table[spot, street][0]
    # The middle two thirds lie within one standard deviation, and a few lie far outside.
    middle = (odds[:, SAMPLES * 5 // 6] - odds[:, SAMPLES // 6]) / 2
    assert middle == pytest.approx(np.full(len(TYPES), spread), rel=0.5)
    assert ((odds[:, -1] - odds[:, 0]) / 2 > 2.7 * spread).mean() > 0.5


def test_people_do_not_keep_to_a_sharp_limit():
    """They sometimes only call with a great hand, and near a limit they go either way."""
    folds, _, raises = PlayerTypes(make_prior()).rules("turn bet medium", 0.27)
    assert 0.6 < raises[:, :, -1].mean() < 0.9
    steps = np.abs(np.diff(folds, axis=2)).max(axis=2)
    assert steps.max() < 0.5


def test_a_higher_price_never_makes_a_type_fold_less():
    types = PlayerTypes(make_prior())
    cheap, dear = (types.rules("river bet medium", cost)[FOLD_] for cost in (0.15, 0.4))
    assert (dear >= cheap - 0.02).all() and dear.mean() > cheap.mean() + 0.2


def test_sizes_are_on_a_scale_of_doublings():
    pot, twice, half = (size_step(size / (1 + 2 * size)) for size in (1, 2, 0.5))
    assert (half, pot, twice) == (-1, 0, 1)
    assert size_step(0) == 0 and size_step(0.5) == 2.5 and size_step(0.001) == -3


def test_people_sometimes_fold_great_hands_and_call_with_nothing():
    types = PlayerTypes(make_prior())
    folds, _, raises = types.rules("flop bet medium", 0.27)
    folds = (folds / (1 - raises)).mean(axis=1)  # among the hands that do not raise
    assert ((0.02 < folds[:, -1]) & (folds[:, -1] < 0.1)).all()
    assert ((0.8 < folds[:, 0]) & (folds[:, 0] < 0.97)).all()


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

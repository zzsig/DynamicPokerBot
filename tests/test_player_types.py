import copy
from random import Random

import numpy as np
import pytest

from pokerbot.boards import board_table, combo_index
from pokerbot.cards import COMBOS
from pokerbot.match import play_hand
from pokerbot.opponents import OPPONENTS
from pokerbot.player_types import (
    BET, BET_AGAIN, BLIND, FILE, INTO, KEEPS_ON, LEADS, LEAKS, LIMPED, NEAR_BASELINE, RAISED,
    RERAISED, SAMPLES, SPOTS, SPREAD, STABS, STEPS, TASTES, PlayerTypes, hand_steps, kind_of, player_types,
    size_bin, spot_of, steps_of, taste_chances)
from pokerbot.public import FOLD_, PASSIVE_, RAISE_, PublicState, walk
from pokerbot.table import CALL, CHECK, Action, Hand, PlayerActed
from test_opponent_model import make_prior


@pytest.fixture(scope="module")
def types():
    return PlayerTypes(make_prior())


def bet(amount):
    return Action("raise", amount)


@pytest.mark.parametrize("actions, kind, size", [
    ([], "pre blind", 0), ([CALL], "pre limped", 0), ([bet(300)], "pre raised", 0),
    ([CALL, bet(500)], "pre limp-raised", 1), ([bet(300), bet(900)], "pre reraised", 0),
    ([bet(300), CALL], "flop free other first", 0),
    ([bet(300), CALL, CHECK], "flop free self second", 0),
    ([CALL, CHECK], "flop free nobody first", 0), ([CALL, CHECK, CHECK], "flop free nobody second", 0),
    ([CALL, bet(300), CALL], "flop free self first", 0),
    ([CALL, bet(300), CALL, CHECK], "flop free other second", 0),
    ([bet(300), CALL, bet(300)], "flop bet by other", -1),
    ([bet(300), CALL, CHECK, bet(600)], "flop bet by leader", 0),
    ([bet(300), CALL, CHECK, bet(300), bet(1200)], "raised", -0.5),
    ([bet(300), CALL, CHECK, bet(1800)], "flop bet by leader", 1.5),
    ([bet(300), CALL, CHECK, bet(6000)], "flop bet by leader", 2),  # 10 pots count as 4
    ([bet(1000), CALL, CHECK, bet(100)], "flop bet by leader", -2),  # and a 20th as a quarter
    ([bet(300), CALL, CHECK, CHECK], "turn free other first quiet", 0),
    ([bet(300), CALL, CHECK, bet(300), CALL], "turn free other first", 0),
    ([CALL, CHECK, CHECK, CHECK], "turn free nobody first", 0),
    ([bet(300), CALL, CHECK, bet(300), CALL, CHECK, CHECK, CHECK], "river free self second quiet", 0)])
def test_the_kind_of_a_decision(actions, kind, size):
    hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 1)
    for action in actions:
        hand.act(action)
    state = PublicState(1)
    for event in hand.history:
        state.apply(event)
    name, step = kind_of(state, hand.view().seat)
    assert name == kind and step == pytest.approx(size, abs=0.13)


@pytest.mark.parametrize("kind, spot", [
    ("pre blind", BLIND), ("pre limped", LIMPED), ("pre raised", RAISED), ("pre limp-raised", RAISED),
    ("pre reraised", RERAISED), ("flop free self first", LEADS), ("turn free self second", KEEPS_ON),
    ("river free self first quiet", KEEPS_ON), ("flop free other first", INTO),
    ("river free other first", INTO), ("turn free other first quiet", STABS),
    ("flop free other second", STABS), ("flop free nobody first", STABS), ("river bet by other", BET),
    ("raised", BET_AGAIN)])
def test_every_kind_belongs_to_a_spot(kind, spot):
    assert spot_of(kind) == spot


def decisions_in_play(hands=400):
    """The state before every decision that random players make."""
    players = (OPPONENTS["random"](), OPPONENTS["maniac"](), OPPONENTS["always-calls"]())
    for number in range(hands):
        rng = Random(number)
        hand = Hand.deal(rng, number % 2)
        play_hand(hand, rng.sample(players, 2), (rng, rng))
        for state, event in walk(hand.history, hand.button):
            if isinstance(event, PlayerActed):
                yield state, event


def test_all_types_only_do_what_is_legal(types):
    met = {}
    for state, event in decisions_in_play():
        kind, size = kind_of(state, event.seat)
        met[kind, size, state.can_raise(event.seat)] = state.situation(event.seat)
    assert {kind for kind, *_ in met} == set(types._first)  # so every kind is played here
    for (kind, size, can_raise), situation in met.items():
        rules = types.rules(kind, size, can_raise)
        assert rules.shape == (3, len(types.common), SAMPLES, STEPS)
        assert rules.min() >= 0 and rules.sum(axis=0) == pytest.approx(1, abs=1e-5)
        strong = types.near_rules(kind, size, can_raise)
        assert strong.shape == (3, len(types._near) * LEAKS, STEPS)
        assert strong.min() >= 0 and strong.sum(axis=0) == pytest.approx(1, abs=1e-5)
        near = types.near_rates(kind, situation)
        assert near.min() >= 0 and near.sum(axis=1) == pytest.approx(1)
        legal = {FOLD_: " free" not in situation, PASSIVE_: True, RAISE_: can_raise}
        for action, allowed in legal.items():
            assert ((rules[action] > 0) == allowed).all()
            assert ((strong[action] > 0) == allowed).all()
            assert ((near[:, action] > 0) == allowed).all()


def average(types, kind, size=0.0, part=slice(None)):
    """How often the average person folds and raises there, with all hands or with a part of them."""
    rules = np.einsum("t,atxs->as", types.common, types.rules(kind, size)) / SAMPLES
    return rules[FOLD_, part].mean(), rules[RAISE_, part].mean()


@pytest.mark.parametrize("kind, counted", [
    # In %, from showing.json and population.json: real people of 2009.
    ("flop free self first", 67), ("flop free self second", 62), ("flop free other first", 12),
    ("flop free other second", 33), ("flop free nobody first", 20), ("flop free nobody second", 40),
    ("turn free self first", 58), ("turn free other first", 8), ("turn free other first quiet", 41),
    ("turn free self second quiet", 36), ("river free self second", 56), ("river free other first", 15),
    ("river free nobody second", 31)])
def test_types_bet_as_often_as_real_people(types, kind, counted):
    # They hold better or worse hands than any two cards there, so this is only roughly the same.
    assert 100 * average(types, kind)[1] == pytest.approx(counted, abs=12)


def test_a_check_to_whoever_raised_says_little_about_the_hand(types):
    best, worst = slice(int(0.9 * STEPS), None), slice(0, STEPS // 2)
    for street in ("flop", "turn"):
        assert average(types, f"{street} free other first", 0, best)[1] < 0.3
    for kind in ("turn free self second", "turn free other first quiet", "river free nobody first"):
        assert average(types, kind, 0, best)[1] > average(types, kind, 0, worst)[1] + 0.2


def test_the_better_the_hand_the_less_people_fold_it(types):
    for kind in ("pre raised", "flop bet by leader", "turn bet by leader", "river bet by leader",
                 "river bet by other", "raised"):
        worst, middle, best = (average(types, kind, 0, part)[0] for part in (
            slice(0, STEPS // 5), slice(2 * STEPS // 5, 3 * STEPS // 5), slice(STEPS - 2, None)))
        assert worst > 0.6 and worst > middle > best + 0.2 and best < 0.12, kind


def test_types_react_to_the_size_of_a_bet(types):
    for kind in ("flop bet by leader", "turn bet by leader", "river bet by leader", "pre raised"):
        small, pot, large = (average(types, kind, size) for size in (-1.5, 0, 1.5))
        assert small[0] < pot[0] < large[0] and large[1] < small[1], kind
        assert average(types, kind, 0.25)[0] == pytest.approx(pot[0], abs=0.1)


def test_who_cannot_raise_calls_with_the_hands_they_would_raise(types):
    for kind in ("pre raised", "flop bet by leader", "raised"):
        free, limited = (types.rules(kind, 0.5, can_raise) for can_raise in (True, False))
        assert free[RAISE_].mean() > 0.02 and not limited[RAISE_].any()
        assert limited[FOLD_] == pytest.approx(free[FOLD_], abs=0.01)
        assert limited[PASSIVE_] == pytest.approx(free[PASSIVE_] + free[RAISE_], abs=0.01)


def test_great_hands_bet_larger_than_middling_ones(types):
    for kind in ("river free self first", "river free self second", "turn free other first quiet"):
        large = np.einsum("t,tsa->s", types.common, types.bet_sizes(kind, 0.0)[:-1, :, 2:])
        assert large[-2:].mean() > large[STEPS // 2:int(0.8 * STEPS)].mean() + 0.1


def test_the_player_near_the_baseline_bets_its_sizes_or_those_of_people(types):
    """Half of each, because another strong player may like other sizes."""
    for kind, size in (("river bet by leader", 0.5), ("turn free self first", 0.0)):
        raises, *strong = (np.exp(types._usual(tables, kind, size)[:, :, 2:])
                           for tables in (types._logits, *types._near[:, None]))
        # Of all people's raises there, how many have each size: common types count more.
        people = sum(share * chances for share, chances in zip(types.common, raises))
        # The strong strategies count alike, also if one of them raises more often.
        ours = np.mean([each[0] / each[0].sum(axis=1, keepdims=True) for each in strong], axis=0)
        halves = [people / people.sum(axis=1, keepdims=True), ours]
        sizes = types.bet_sizes(kind, size)
        assert sizes.shape == (len(types.common) + 1, STEPS, 4) and sizes.min() > 0.01
        assert sizes.sum(axis=2) == pytest.approx(1)
        assert sizes[-1] == pytest.approx(0.95 * (halves[0] + halves[1]) / 2 + 0.05 / 4)
        assert abs(halves[0] - halves[1]).max() > 0.1


def test_strong_players_bluff_more_and_fold_poor_hands_more_than_people(types):
    """What tells them from weak players, although both may bet and fold as often."""
    poor, good = slice(0, STEPS // 4), slice(int(0.85 * STEPS), None)
    for kind in ("flop free nobody second", "turn free other second quiet",
                 "river free self second quiet", "river free other second"):
        strong = types.near_rules(kind, 0.0)[RAISE_][0]
        assert strong[poor].mean() > average(types, kind, 0, poor)[1] + 0.1, kind
    for kind in ("pre raised", "turn bet by leader", "river bet by other", "raised"):
        strong = types.near_rules(kind, 0.0)[FOLD_][0]
        assert strong[poor].mean() > average(types, kind, 0, poor)[0] + 0.05, kind
        assert strong[good].mean() < average(types, kind, 0, good)[0] - 0.05, kind


def test_the_sizes_of_raises_depend_on_the_bet_they_answer(types):
    for kind in ("flop bet by leader", "raised"):
        assert abs(types.bet_sizes(kind, -1.0) - types.bet_sizes(kind, 1.0)).max() > 0.05


@pytest.mark.parametrize("share, expected", [(0.3, 0), (0.5, 1), (1.0, 2), (1.2, 3), (4, 3)])
def test_sizes_of_bets_and_raises(share, expected):
    state = PublicState(1)
    state.street, state.bets, state.paid = "flop", [0, 0], [500, 500]
    assert size_bin(state, 0, round(share * 1000)) == expected
    state = state.after_raise(0, 500)  # calling makes the pot 2000
    assert size_bin(state, 1, 500 + round(share * 2000)) == expected


def place(hole):
    return hand_steps(())[combo_index(hole)]


def test_people_like_suited_and_connected_cards_before_the_flop():
    assert place(("Ac", "Ad")) == STEPS - 1 and place(("7c", "2d")) == 0
    assert place(("8c", "7c")) > place(("8c", "7d")) > place(("8c", "3d"))
    strength = board_table(()).strength
    stronger = combo_index(("Kc", "4d")), combo_index(("7c", "6c"))
    assert strength[stronger[0]] > strength[stronger[1]]
    assert place(("Kc", "4d")) < place(("7c", "6c"))
    assert place(("8c", "7c")) == place(("7h", "8h"))  # which suit does not matter
    # Every step still holds about as many hands.
    assert np.bincount(hand_steps(()), minlength=STEPS) == pytest.approx(
        np.full(STEPS, len(COMBOS) / STEPS), abs=14)


def test_after_the_flop_hands_are_ranked_by_strength():
    board = "Kh", "8d", "3s"
    table = board_table(board)
    steps, order = hand_steps(board), table.order[table.possible[table.order]]
    assert (np.diff(steps[order]) >= 0).all() and steps.min() == 0 and steps.max() == STEPS - 1
    assert (steps_of(np.array([0, 0.5, 1])) == [0, STEPS // 2, STEPS - 1]).all()


def test_the_names_fit_how_the_types_play(types):
    def every(kind, action, size=0.0):
        rates = types.rules(kind, size)[action].mean(axis=(1, 2))
        return dict(zip(types.names, rates.tolist()))

    first = every("pre blind", FOLD_)
    assert first["folds too much before the flop"] == max(first.values())
    raises = every("pre blind", RAISE_)
    assert raises["raises often, but folds to raises"] == max(raises.values())
    assert every("pre reraised", FOLD_)["raises often, but folds to raises"] == max(
        every("pre reraised", FOLD_).values())
    assert raises["calls nearly everything before the flop"] == min(raises.values())
    calls = every("pre raised", FOLD_)
    assert calls["calls too many raises before the flop"] < np.mean(list(calls.values())) - 0.1
    kind = "turn free other first quiet"
    large = types.bet_sizes(kind, 0.0)[:-1, STEPS // 2:, 2:].sum(axis=2).mean(axis=1)
    large = dict(zip(types.names, large.tolist()))
    assert "bets often, but small" in sorted(large, key=large.get)[:2]
    assert sorted(large, key=large.get)[-2:] == [
        "plays like most, but bets large", "raises often and always bets large"]
    assert every(kind, RAISE_)["bets often, but small"] > np.mean(list(every(kind, RAISE_).values()))
    poor = np.mean([types.rules(name, 0.0)[RAISE_][:, :, :STEPS // 3].mean(axis=(1, 2)) for name in (
        "flop free self first", "turn free self first", "river free self first",
        "turn free other first quiet", "river free other first quiet")], axis=0)
    assert types.names[poor.argmin()] == "bets good hands, but rarely bluffs"


def test_people_of_a_type_differ(types):
    odds = types._habits[STABS]
    for habit, spread in SPREAD.items():
        size = np.sort(np.abs(odds[habit]), axis=1)
        assert size[:, SAMPLES // 2] == pytest.approx(np.full(len(types.common), 0.82 * spread), rel=0.05)
        # One in ten is about three times as unusual as most, and a few much more.
        assert (size[:, int(0.9 * SAMPLES)] > 2.7 * spread).all() and (size[:, -1] > 8 * spread).all()
        assert abs(odds[habit].mean()) < 1e-9
    # An honest player bets good hands more and poor ones less than others of the type.
    bets = types.rules("turn free other first quiet", 0.0)[RAISE_][0]
    tilt = (bets[:, -4:].mean(axis=1) - bets[:, :10].mean(axis=1))
    assert np.corrcoef(tilt, odds["honest"][0])[0, 1] > 0.6


def test_a_person_of_any_type_may_call_nearly_everything(types):
    """Final test J: who seemed impossible was never learned."""
    for kind in ("flop bet by leader", "turn bet by leader", "river bet by leader"):
        folds = types.rules(kind, 0.5)[FOLD_].mean(axis=2)
        assert (folds.min(axis=1) < 0.05).all() and (folds.max(axis=1) > 0.8).all()


def test_half_of_the_players_near_the_baseline_have_no_leak(types):
    for kind, situation in (("pre blind", "preflop blind"), ("flop bet by leader", "flop bet medium")):
        usual, rates = types.prior.rates(situation), types.near_rates(kind, situation)
        same = np.isclose(rates, usual).all(axis=1)
        assert same.mean() == 0.5
        assert rates[~same, FOLD_].min() < usual[FOLD_] < rates[:, FOLD_].max()


def test_a_leak_makes_a_strong_player_fold_or_raise_more_with_every_hand(types):
    """The same leaks count for `near_rates` and `near_rules`."""
    for kind in ("pre blind", "flop bet by leader"):
        for first in range(0, len(types._near) * LEAKS, LEAKS):  # for each strong strategy
            here = slice(first, first + LEAKS)
            leaks, rules = types._leaks[spot_of(kind)][here], types.near_rules(kind, 0.0)[:, here]
            assert (leaks[:LEAKS // 2] == 1).all() and (rules[:, :LEAKS // 2] == rules[:, :1]).all()
            for action, factor in ((FOLD_, leaks[:, 0]), (RAISE_, leaks[:, 1])):
                step = np.argmin(abs(rules[action, 0] - 0.3))  # a hand that they sometimes do it with
                odds = rules[action, :, step] / rules[PASSIVE_, :, step]
                assert odds / odds[0] == pytest.approx(factor, rel=0.02)


def test_each_strong_strategy_has_its_own_rules(types):
    assert len(types._near) == len(np.load(FILE)["strong"]) == 4
    unlike = []
    for kind in ("pre raised", "flop bet by leader", "river free nobody second"):
        rules = types.near_rules(kind, 0.5 * (" free" not in kind))
        for number, table in enumerate(types._near):
            usual = np.exp(types._usual(table[None], kind, 0.5 * (" free" not in kind))[0])
            usual /= usual.sum(axis=1, keepdims=True)
            expected = np.stack([usual[:, 0], usual[:, 1], usual[:, 2:].sum(axis=1)])
            assert rules[:, number * LEAKS] == pytest.approx(expected, abs=0.02)
        starts = rules[:, ::LEAKS]
        unlike.append(min(abs(starts[:, a] - starts[:, b]).max() for a in range(4) for b in range(a)))
    assert min(unlike) > 0.05


@pytest.mark.parametrize("can_raise", [True, False])
def test_the_strong_rules_are_those_of_players_near_the_baseline_without_a_leak(types, can_raise):
    for kind in ("pre raised", "flop bet by leader", "river free nobody second"):
        strong = types.strong_rules(kind, 0.5, can_raise)
        assert strong.shape == (3, types.strategies, STEPS)
        assert strong == pytest.approx(types.near_rules(kind, 0.5, can_raise)[:, ::LEAKS])


def test_a_taste_is_for_one_size_or_two_or_none():
    assert (TASTES[0] == 1).all() and (TASTES.max(axis=1) == 1).all() and TASTES.min() > 0
    liked = [tuple(np.flatnonzero(row == 1)) for row in TASTES[1:]]
    assert sorted(set(liked)) == sorted([(0,), (1,), (2,), (3,), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
    assert len(np.unique(TASTES, axis=0)) == len(TASTES)


@pytest.mark.parametrize("kind, size", [
    ("flop bet by leader", 0.0), ("river free self second", 0.0), ("raised", 0.5), ("raised", -1.0)])
def test_a_taste_changes_the_sizes_of_every_type_and_hand(types, kind, size):
    usual, sizes = types.bet_sizes(kind, size), types.sizes_by_taste(kind, size)
    assert sizes.shape == (len(types.names), len(TASTES), STEPS, 4)
    assert sizes.sum(axis=-1) == pytest.approx(np.ones(sizes.shape[:-1])) and sizes.min() >= 0.005 - 1e-9
    assert sizes[:, 0] == pytest.approx(0.98 * usual + 0.005)
    for taste, factors in enumerate(TASTES):
        odds = (sizes[:, taste] - 0.005) / usual  # in proportion to the factors
        assert odds / odds.max(axis=-1, keepdims=True) == pytest.approx(np.broadcast_to(factors, odds.shape))
    only = TASTES[1:5] == 1  # the strongest tastes for one size
    assert (only == np.eye(4, dtype=bool)).all()
    assert all(sizes[:, 1 + one, :, one].mean() > 0.6 for one in range(4))


def test_only_a_strong_player_is_expected_to_use_a_single_size():
    """Real people have mild tastes. Strong tastes explained their bets no better."""
    chances = taste_chances(8)
    assert chances.shape == (9, len(TASTES)) and chances.sum(axis=1) == pytest.approx(np.ones(9))
    assert (chances[:-1] == chances[0]).all()
    people, strong = chances[[0, -1]]
    assert people[0] == pytest.approx(0.7) and strong[0] == pytest.approx(0.3)
    assert TASTES[people > 0].min() == 0.2 and (people > 0).sum() == 5
    assert (strong[1:] == strong[1]).all() and strong[1] > 0


def test_types_are_shared_and_always_the_same():
    prior = make_prior()
    types = player_types(prior)
    assert player_types(prior) is types and copy.deepcopy(types) is types
    kind = "flop bet by leader", 0.25
    assert (PlayerTypes(prior).rules(*kind) == types.rules(*kind)).all()
    assert types.common.sum() == pytest.approx(1) and set(types._habits) == set(SPOTS)
    assert types.names[-1] == NEAR_BASELINE and len(set(types.names)) == len(types.common) + 1

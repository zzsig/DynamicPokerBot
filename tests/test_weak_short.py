"""How the weak players play with fewer than 60 big blinds."""

import math
from dataclasses import replace
from random import Random

import numpy as np
import pytest

from pokerbot.game.table import CALL, FOLD, Hand
from pokerbot.opponents import weak
from pokerbot.opponents.weak import AVERAGE, PRACTICE, Kind, Person
from pokerbot.opponents.weak_final import Moody
from test_weak import CHECK, SOMEONE, every_hand, raise_to, spot


@pytest.fixture
def unmoved(monkeypatch):
    """People whose habits stay the same with few big blinds, to test everything else."""
    monkeypatch.setattr(weak, "MOVES", tuple((most, 0.0) for most, _ in weak.MOVES))


def all_in_share(habits, view):
    """Which part of someone's bets and raises puts in everything."""
    decision = Person(habits).decide(view)
    raises = {a: p for a, p in zip(decision.actions, decision.probabilities) if a.kind == "raise"}
    assert len(raises) > 1
    return raises[raise_to(view.max_raise_to)] / sum(raises.values())


def test_habits_only_move_with_few_big_blinds(monkeypatch):
    moves, vary = [], weak.Habits.vary
    monkeypatch.setattr(weak.Habits, "vary", lambda self, rng, by=1.0: (
        moves.append(by), vary(self, rng, by))[1])
    weak._moved.cache_clear()
    for number, stack in enumerate((1_000, 1_700, 1_750, 5_950, 6_000, 10_000)):
        Person(SOMEONE, f"new {number}").decide(spot("Kh 9d", stack=stack))
    assert moves == [0.9, 0.9, 0.6, 0.6]


def test_the_same_person_moves_the_same_way():
    view = spot("Kh 9d", stack=2_500)
    assert Person(AVERAGE, "a").decide(view) == Person(AVERAGE, "a").decide(view)
    assert Person(AVERAGE, "a").decide(view) != Person(AVERAGE, "b").decide(view)
    assert PRACTICE["nit"].meet("a").decide(view) != Person(
        PRACTICE["nit"].meet("a").habits, "b").decide(view)
    odds = {stack: [] for stack in (10_000, 2_500, 1_200)}
    for number in range(300):
        for stack, values in odds.items():
            view = spot("Ah Ad", "", [raise_to(250)], 1, stack=stack)
            fold = Person(replace(SOMEONE, mixes=0.5), str(number)).decide(view).probability(FOLD)
            values.append(math.log(fold / (1 - fold)))
    assert np.std(odds[10_000]) < 1e-9 < 0.05 < np.std(odds[2_500]) < np.std(odds[1_200])
    assert np.corrcoef(odds[2_500], odds[1_200])[0, 1] > 0.95


def test_a_moody_person_moves_too():
    view, calm = spot("Kh 9d", stack=2_500), {"every": 9, "lasts": 1, "first": 5}
    people = [Moody(AVERAGE, AVERAGE, **calm, name=name) for name in ("a", "a", "b")]
    decisions = [person.decide(view) for person in people]
    assert decisions[0] == decisions[1] != decisions[2]


@pytest.mark.parametrize("actions, button, stack, share", [
    ([], 0, 500, 1 / 2), ([], 0, 1_000, 1 / 5), ([], 0, 3_000, 1 / 37),
    ([CALL], 1, 1_000, 1 / 5),
    ([raise_to(250)], 1, 1_700, 1 / 2), ([raise_to(250)], 1, 3_400, 1 / 5),
    ([raise_to(300), raise_to(700)], 0, 3_000, 4 / 5),
    ([raise_to(200), raise_to(400), raise_to(700)], 1, 3_000, 4 / 5)])
def test_puts_everything_in_at_once_before_the_flop(unmoved, actions, button, stack, share):
    view = spot("Ah Ad", "", actions, button, stack=stack)
    assert all_in_share(SOMEONE, view) == pytest.approx(share)


@pytest.mark.parametrize("bet, stack, share", [
    (None, 900, 1 / 4), (None, 1_500, 1 / 13), (200, 900, 1 / (1 + 3 * 0.4 ** 2)),
    (200, 2_500, 1 / 13)])
def test_puts_everything_in_at_once_after_the_flop(unmoved, bet, stack, share):
    """What counts is how many times the pot is left, once a bet is called."""
    actions = [raise_to(300), CALL, raise_to(bet) if bet else CHECK]
    habits = replace(SOMEONE, bet_size=0.2, raise_times=2.0)
    view = spot("9h 9c", "Kc 9d 4s", actions, stack=stack)
    assert all_in_share(habits, view) == pytest.approx(share)


def test_leaves_little_behind_but_not_next_to_nothing(unmoved):
    # With more chips the rest goes in from three fifths on: see test_weak.
    for size, left in ((28.5, 150), (29.0, None)):
        decision = Person(replace(SOMEONE, open_size=size)).decide(spot("Ah Ad", stack=3_000))
        assert {a.raise_to for a in decision.actions if a.kind == "raise"} == (
            {3_000 - left, 3_000} if left else {3_000})


@pytest.mark.parametrize("actions, button, stack, share", [
    # The big blind faces an all in at once: 0.55 of all hands would call a usual raise.
    ([raise_to(1_000)], 1, 1_000, 0.55 * (2 / 9) ** (1.3 * 0.45)),
    ([raise_to(4_000)], 1, 4_000, 0.55 * (2 / 39) ** (1.3 * 0.45)),
    # Someone who raised to three or put in nine themselves.
    ([raise_to(300), raise_to(500)], 0, 500, 0.25 * 1.3),
    ([raise_to(300), raise_to(2_000)], 0, 2_000, 0.25 * (8 / 17) ** (1.75 * 0.45)),
    ([raise_to(300), raise_to(900), raise_to(4_500)], 1, 4_500,
     2.5 * 0.06 * (15 / 36) ** 0.45)])
def test_calls_an_all_in_with_fewer_hands_the_more_it_costs(unmoved, actions, button, stack,
                                                            share):
    assert [1 - share, share, 0] == every_hand(SOMEONE, actions, button, stack)


def test_seldom_calls_an_all_in_after_only_calling(unmoved):
    # Of the 0.35 + 0.65 * 0.4 that it plays from the button.
    def calls(stack):
        fold, call, raised = every_hand(SOMEONE, [CALL, raise_to(stack)], 0, stack).expected
        assert not raised
        return call / 0.61

    folds_more = 0.45 / (1 - AVERAGE.defends)
    for stack in (1_000, 3_000):
        kept = (1.2 / (stack / 100 - 1)) ** (1.55 * 0.45 * folds_more)
        assert calls(stack) == pytest.approx(kept, abs=0.05)


def test_an_ordinary_raise_is_met_as_with_more_chips(unmoved):
    for actions, button in (([raise_to(300)], 1), ([raise_to(300), raise_to(800)], 0),
                            ([CALL, raise_to(400)], 0)):
        few, many = (every_hand(SOMEONE, actions, button, stack).expected
                     for stack in (5_500, 10_000))
        assert few[0] == pytest.approx(many[0], abs=1e-6)


def test_raises_once_more_with_more_hands(unmoved):
    actions, eager = [raise_to(300), raise_to(800)], replace(SOMEONE, all_in_with=0.2)
    for stack, times in ((10_000, 1), (5_900, 1), (3_000, 1.5), (1_500, 3)):
        assert every_hand(eager, actions, 0, stack).expected[2] == pytest.approx(
            0.2 * times, abs=0.02)
    # Also after raising a raise, where people raise 1.3 times as many.
    actions = [raise_to(300), raise_to(700), raise_to(1_200)]
    for stack, times in ((10_000, 1.3), (3_000, 1.3 * 1.5), (2_250, 1.3 * 2)):
        assert every_hand(eager, actions, 1, stack).expected[2] == pytest.approx(
            0.2 * times, abs=0.02)
    # Not in the first two raises.
    for actions, button in (([], 0), ([raise_to(250)], 1)):
        few, many = (every_hand(SOMEONE, actions, button, stack).expected[2]
                     for stack in (1_500, 10_000))
        assert few == pytest.approx(many, abs=1e-6)


@pytest.mark.parametrize("stack, real", [
    (1_000, {"all in at first": 0.23, "all in of second raises": 0.74, "folds to it at once": 0.77,
             "folds to it after raising": 0.27}),
    (2_000, {"all in at first": 0.04, "all in of second raises": 0.42, "folds to it at once": 0.82,
             "folds to it after raising": 0.57, "all in after the flop": 0.10}),
    (4_000, {"all in at first": 0.01, "all in of second raises": 0.13, "folds to it at once": 0.91,
             "folds to it after raising": 0.80, "all in after the flop": 0.05})])
def test_goes_all_in_and_folds_to_it_like_real_people(stack, real):
    """Against the counts of casual people with 8 to 12, 17 to 25 and 35 to 50 big blinds.

    With 8 to 12 they bet less after the flop, in smaller pots, so that is not compared.
    """
    counts, rng, average = {}, Random(5), Kind(AVERAGE)

    def count(what, happened):
        times, chances = counts.get(what, (0, 0))
        counts[what] = times + happened, chances + 1

    for number in range(16_000):
        if number % 25 == 0:
            people = [average.meet(f"{number}-{seat}") for seat in (0, 1)]
        hand, raises, raised = Hand.deal(rng, number % 2, stack), 0, set()
        while not hand.finished:
            view = hand.view()
            action = people[hand.actor].act(view, rng)
            everything = action.kind == "raise" and action.raise_to == view.max_raise_to
            if view.street != "preflop":
                if action.kind == "raise":
                    count("all in after the flop", everything)
            elif view.can_raise:
                if action.kind == "raise" and raises < 2:
                    count(("all in at first", "all in of second raises")[raises], everything)
            elif raises == 1 and view.seat != view.button:
                count("folds to it at once", action == FOLD)
            elif raises == 2 and view.seat in raised:
                count("folds to it after raising", action == FOLD)
            if action.kind == "raise":
                raises, raised = raises + 1, raised | {view.seat}
            hand.act(action)
    rates = {what: counts[what][0] / counts[what][1] for what in real}
    assert rates == pytest.approx(real, abs=0.1)

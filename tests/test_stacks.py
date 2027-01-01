from dataclasses import replace
from random import Random

import pytest

from conftest import PREFLOP_GROUPS, StubStrategy, representative, toy_bucket
from pokerbot.game.cards import COMBOS, DECK, preflop_class
from pokerbot.game.table import CALL, CHECK, FOLD, STACK, Action, Hand
from pokerbot.measuring.attack import Attacker, attack_hand
from pokerbot.opponents.scripted import RandomBot
from pokerbot.strategies import pushfold
from pokerbot.strategies.stacks import AnyStack, Settings, at_full_stack
from pokerbot.strategies.strategy import GtoStrategy


def raise_to(amount):
    return Action("raise", amount)


def view_after(actions, stack, deck=DECK[:9], button=0):
    hand = Hand(deck, button, stack)
    for action in actions:
        hand.act(action)
    return hand.view()


@pytest.fixture
def strategy():
    return AnyStack(StubStrategy(), Settings(push_fold=1000, commit=0.5))


def legal(view, action):
    if action.kind == "raise":
        return view.can_raise and view.min_raise_to <= action.raise_to <= view.max_raise_to
    return action == view.passive or (action == FOLD and view.to_call)


def test_full_stacks_are_played_by_the_strategy_itself(strategy):
    view = view_after([CALL], STACK)
    assert strategy.decide(view) == strategy.base.decide(view)
    assert strategy.spot(view) == strategy.base.spot(view)
    assert strategy.checksums() == strategy.base.checksums() and strategy.gaps == "nearest"


def test_deeper_stacks_are_refused(strategy):
    with pytest.raises(ValueError, match="No strategy for stacks above"):
        strategy.decide(view_after([], STACK + 1))


@pytest.mark.parametrize("push_fold", [0, 1000, STACK])
def test_every_choice_is_legal_at_any_stack(push_fold):
    strategy = AnyStack(StubStrategy(), Settings(push_fold=push_fold))
    rng, other, sources = Random(8), RandomBot(), set()
    for number in range(250):
        hand = Hand.deal(rng, number % 2, int(10 ** rng.uniform(1.71, 4)))
        while not hand.finished:
            view = hand.view()
            decision = strategy.decide(view)
            sources.add(decision.source)
            assert sum(decision.probabilities) == pytest.approx(1)
            assert len(set(decision.actions)) == len(decision.actions)
            for action, probability in zip(decision.actions, decision.probabilities):
                assert probability >= 0
                # The strategy may list a fold where checking is free, but it never picks it.
                assert legal(view, action) or (action == FOLD and not probability)
            hand.act(decision.pick(rng) if number % 3 else other.act(view, rng))
    assert "push or fold" in sources


# All in or fold

@pytest.mark.parametrize("hole", ["As Ah", "7c 2d", "Kd 4d"])
def test_the_button_follows_the_solution(strategy, hole):
    deck = [*hole.split(), *[card for card in DECK if card not in hole.split()][:7]]
    decision = strategy.decide(view_after([], 800, deck))
    push = pushfold.solve(800)[0][pushfold.CLASS_INDEX[preflop_class(tuple(hole.split()))]]
    assert decision.actions == (FOLD, raise_to(800))
    assert decision.probabilities == pytest.approx((1 - push, push))


def test_the_big_blind_answers_an_all_in_with_the_solution(strategy):
    for hole in (("As", "Ah"), ("7c", "2d"), ("Qd", "9d")):
        rest = [card for card in DECK if card not in hole]
        view = view_after([raise_to(800)], 800, [*rest[:2], *hole, *rest[2:7]])
        call = pushfold.solve(800)[1][pushfold.CLASS_INDEX[preflop_class(hole)]]
        decision = strategy.decide(view)
        assert decision.actions == (FOLD, CALL)
        assert decision.probabilities == pytest.approx((1 - call, call))


def test_calling_a_big_blind_who_is_all_in(strategy):
    decision = strategy.decide(view_after([], 90))
    assert decision.actions == (FOLD, CALL) and decision.probabilities[1] == pytest.approx(1)


def test_only_these_two_spots_are_all_in_or_fold(strategy):
    def source(actions, stack):
        return strategy.decide(view_after(actions, stack)).source

    assert source([], 1000) == "push or fold" == source([raise_to(1000)], 1000)
    assert source([], 1001) != "push or fold"
    assert source([raise_to(6000)], 6000) == "push or fold"  # an all-in is answered at any stack
    for actions in ([CALL], [raise_to(250)], [CALL, raise_to(1000)], [CALL, CHECK]):
        assert source(actions, 1000) != "push or fold"


# Fitting the 100 big blind strategy

def test_betting_is_read_as_if_both_had_full_stacks():
    """The view a full-stack hand gives after the same cards and betting."""
    rng, bot, compared = Random(5), RandomBot(), 0
    topped_up = 0
    for number in range(300):
        deck, stack = rng.sample(DECK, 9), rng.randint(200, 4000)
        short, full = Hand(deck, number % 2, stack), Hand(deck, number % 2)
        while not short.finished:
            view = short.view()
            assert at_full_stack(view) == full.view()
            compared += 1
            action = bot.act(view, rng)
            short.act(action)
            try:
                full.act(action)
            except ValueError:  # an all-in below the smallest raise, which a full stack cannot make
                assert action.raise_to < full.view().min_raise_to
                full.act(raise_to(full.view().min_raise_to))
                assert at_full_stack(short.view()) == full.view()
                topped_up += 1
                break
    assert compared > 500 and topped_up > 10


class Menu(StubStrategy):
    """Offers fixed raises, each as likely as its place in the list."""

    def __init__(self, *sizes):
        super().__init__()
        self.sizes = sizes

    def spot(self, view):
        spot = super().spot(view)
        return replace(spot, actions=spot.actions[:2] + tuple(map(raise_to, self.sizes)))

    def decide_for(self, spot, group):
        count = len(spot.actions)
        total = count * (count + 1) / 2
        return replace(super().decide_for(replace(spot, actions=spot.actions[:2]), group),
                       actions=spot.actions,
                       probabilities=tuple((i + 1) / total for i in range(count)))


def test_big_bets_become_all_in_and_merge():
    strategy = AnyStack(Menu(300, 999, 1000, 10_000), Settings(push_fold=0, commit=0.5))
    decision = strategy.decide(view_after([], 2000))
    assert decision.actions == (FOLD, CALL, raise_to(300), raise_to(999), raise_to(2000))
    assert decision.probabilities == pytest.approx([n / 21 for n in (1, 2, 3, 4, 11)])


def test_chips_from_earlier_streets_count_toward_going_all_in():
    strategy = AnyStack(Menu(300), Settings(push_fold=0, commit=0.5))
    flop = [raise_to(700), CALL]
    assert strategy.decide(view_after(flop, 2001)).actions[-1] == raise_to(300)
    assert strategy.decide(view_after(flop, 2000)).actions[-1] == raise_to(1300)


def test_a_raise_that_is_not_possible_becomes_a_call():
    strategy = AnyStack(Menu(5000, 10_000), Settings(push_fold=0))
    decision = strategy.decide(view_after([CALL, raise_to(2000)], 2000))
    assert decision.actions == (FOLD, CALL)
    assert decision.probabilities == pytest.approx((0.1, 0.9))


def test_a_small_raise_is_moved_up_to_the_smallest_legal_one():
    strategy = AnyStack(Menu(150), Settings(push_fold=0))
    assert strategy.decide(view_after([], 2000)).actions[-1] == raise_to(200)


def test_the_real_strategy_format_works_at_any_stack(toy):
    strategy = AnyStack(GtoStrategy(toy[0], bucket=toy_bucket))
    rng = Random(3)
    for number in range(80):
        hand = Hand.deal(rng, number % 2, rng.randint(51, STACK))
        while not hand.finished:
            hand.act(strategy.decide(hand.view()).pick(rng))


# The attacker

@pytest.mark.parametrize("stack", [60, 400, 2500])
def test_the_attacker_can_read_it(strategy, stack):
    """It asks for each group of cards separately, which must match what the bot does."""
    for hand in range(20):
        assert abs(attack_hand(Attacker(strategy), 1, hand, stack)) <= stack
    view = view_after([], stack)
    spot = strategy.spot(view)
    for name in PREFLOP_GROUPS[::20]:
        hole = representative(name)
        assert hole in COMBOS or hole[::-1] in COMBOS
        group = strategy.card_group(hole, ())
        assert strategy.decide_for(spot, group) == strategy.decide(replace(view, hole=hole))

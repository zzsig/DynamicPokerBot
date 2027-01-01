from random import Random

import pytest

from pokerbot.game.public import KIND, PublicState, price, walk
from pokerbot.game.table import CALL, CHECK, STACK, Action, Hand, PlayerActed
from pokerbot.opponents.scripted import RandomBot

DECK = "As Ah Ks Kh 2c 7d 9h Js 3c".split()


def play(*actions, button=0):
    hand = Hand(DECK, button)
    for action in actions:
        hand.act(action)
    return hand


def situations(hand):
    return [state.situation(event.seat) for state, event in walk(hand.history, hand.button,
                                                                      hand.stack)
            if isinstance(event, PlayerActed)]


@pytest.mark.parametrize("stack", [None, 60, 100, 230, 2500])
def test_state_agrees_with_the_table_in_random_hands(stack):
    rng, bot = Random(3), RandomBot()
    for number in range(200):
        hand = Hand.deal(rng, number % 2, stack or STACK)
        while not hand.finished:
            view, state = hand.view(), PublicState(hand.button, hand.stack)
            for event in view.history:
                state.apply(event)
            assert (state.street, state.board) == (view.street, view.board)
            assert tuple(state.paid) == view.contributed
            assert tuple(state.bets) == view.street_bets
            assert state.to_call(view.seat) == view.to_call
            assert state.can_raise(view.seat) == view.can_raise
            hand.act(bot.act(view, rng))


def test_after_raise_matches_the_table():
    hand = play(CALL)
    state = PublicState(0)
    for event in hand.history:
        state.apply(event)
    new = state.after_raise(1, 400)
    hand.act(Action("raise", 400))
    assert tuple(new.paid) == hand.view().contributed
    assert new.situation(0) == "preflop limped, bet large"
    assert state.paid == [100, 100] and state.raises == 0  # the original is unchanged


def test_names_of_situations():
    hand = play(Action("raise", 300), CALL, CHECK, Action("raise", 200), Action("raise", 900),
                CALL, CHECK, CHECK, Action("raise", 300))
    assert situations(hand) == [
        "preflop blind", "preflop bet large", "flop free after calling", "flop free after raising",
        "flop bet small", "flop raised medium", "turn free after raising",
        "turn free after calling", "river free after raising"]


@pytest.mark.parametrize("bet, size", [
    (240, "small"), (241, "medium"), (480, "medium"), (481, "large")])
def test_sizes_change_at_two_and_four_fifths_of_the_pot(bet, size):
    hand = play(Action("raise", 300), CALL, Action("raise", bet), CALL)  # into a pot of 600
    assert situations(hand)[-1] == f"flop bet {size}"


def test_all_in_leaves_no_raise():
    assert situations(play(Action("raise", STACK), CALL))[-1] == "preflop bet all-in"


def test_price():
    state = PublicState(0)
    assert price(state, 0) == 50 / 200
    assert price(state.after_raise(0, 300), 1) == pytest.approx(200 / 600)


def test_every_kind_of_action_has_a_number():
    assert KIND["check"] == KIND["call"] and len(set(KIND.values())) == 3


def test_a_short_all_in_cannot_be_raised():
    state = PublicState(0, 900).after_raise(0, 900)
    assert not state.can_raise(1) and state.situation(1) == "preflop bet all-in"
    assert PublicState(0, 901).after_raise(0, 900).can_raise(1)
    assert not PublicState(0, 100).can_raise(0)

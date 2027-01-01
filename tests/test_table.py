from dataclasses import fields
from random import Random

import pytest

from pokerbot.game.cards import DECK
from pokerbot.game.table import (
    CALL, CHECK, FOLD, STACK, Action, BoardDealt, Hand, PlayerActed, View,
)

DECK_9 = "As Ah Ks Kh 2c 7d 9h Js 3c".split()


def raise_to(amount):
    return Action("raise", amount)


def play(actions, deck=DECK_9, button=0):
    hand = Hand(deck, button)
    for action in actions:
        hand.act(action)
    return hand


def test_blinds_and_order_of_play():
    hand = Hand(DECK_9, button=1)
    assert hand.actor == 1 and hand.stacks == [9900, 9950]
    hand.act(CALL)
    assert hand.actor == 0 and hand.street == "preflop"  # the big blind still has its option
    hand.act(CHECK)
    assert hand.street == "flop" and hand.actor == 0  # the button now acts last
    assert hand.board == ("2c", "7d", "9h")


def test_big_blind_can_raise_after_a_limp():
    view = play([CALL]).view()
    assert (view.to_call, view.min_raise_to, view.max_raise_to) == (0, 200, STACK)


def test_streets_run_to_a_showdown():
    hand = play([CALL, CHECK] + [CHECK] * 6)
    assert hand.finished and hand.board == tuple(DECK_9[4:])
    assert hand.winnings() == (100, -100)


def test_fold_loses_only_what_was_put_in():
    assert play([FOLD]).winnings() == (-50, 50)
    assert play([raise_to(300), FOLD]).winnings() == (100, -100)


def test_minimum_raise_grows_with_the_last_raise():
    hand = Hand(DECK_9, 0)
    assert hand.view().min_raise_to == 200
    hand.act(raise_to(500))  # raises by 400
    assert hand.view().min_raise_to == 900
    hand.act(raise_to(900))
    assert hand.view().min_raise_to == 1300
    hand.act(CALL)
    assert hand.view().min_raise_to == 100  # resets on each street


def test_all_in_below_the_minimum_raise():
    hand = play([raise_to(6000)])
    view = hand.view()
    assert (view.min_raise_to, view.max_raise_to) == (STACK, STACK)
    hand.act(raise_to(STACK))
    assert not hand.view().can_raise and hand.view().to_call == 4000


def test_all_in_and_call_deals_the_rest_of_the_board():
    hand = play([raise_to(STACK), CALL])
    assert hand.finished and hand.winnings() == (STACK, -STACK)
    assert [e.street for e in hand.history if isinstance(e, BoardDealt)] == ["flop", "turn", "river"]


def test_unmatched_all_in_is_returned():
    assert play([raise_to(STACK), FOLD]).winnings() == (100, -100)


def test_split_pot():
    deck = "As Kh Ad Kc 2c 7d 9h Js 3c".split()
    assert play([raise_to(333), CALL] + [CHECK] * 6, deck).winnings() == (0, 0)


@pytest.mark.parametrize("before, action", [
    ([], CHECK), ([CALL], CALL), ([], raise_to(199)), ([], raise_to(STACK + 1)),
    ([], Action("raise", 250.0)), ([], Action("bet")), ([raise_to(STACK)], raise_to(STACK)),
    ([FOLD], CALL)])
def test_illegal_actions_are_refused(before, action):
    with pytest.raises(ValueError):
        play([*before, action])


def test_bad_deals_are_refused():
    with pytest.raises(ValueError):
        Hand(DECK_9[:8] + ["As"], 0)
    with pytest.raises(ValueError):
        Hand(DECK_9[:8], 0)
    with pytest.raises(ValueError):
        Hand(DECK_9, 2)


def test_the_hand_must_be_over_or_running():
    with pytest.raises(ValueError):
        play([FOLD]).view()
    with pytest.raises(ValueError):
        play([]).winnings()


def test_view_never_shows_hidden_cards():
    hand = Hand(DECK_9, 0)
    hand.act(CALL)
    view = hand.view()
    shown = repr([getattr(view, field.name) for field in fields(View)])
    assert "Ks" in shown and "As" not in shown and "2c" not in shown


def test_raise_to_is_moved_into_the_legal_range():
    view = Hand(DECK_9, 0).view()
    assert view.raise_to(1).raise_to == 200 and view.raise_to(10**6).raise_to == STACK


def random_action(view, rng):
    options = [view.passive, view.passive, FOLD if view.to_call else CHECK]
    if view.can_raise:
        small = min(view.max_raise_to, view.min_raise_to + view.pot)
        options += [raise_to(rng.randint(view.min_raise_to, small)), raise_to(view.max_raise_to)]
    return rng.choice(options)


@pytest.mark.parametrize("sizes", ["full", "any", "blinds"])
def test_random_hands_match_pokerkit(sizes):
    """PokerKit is an independent engine: legal amounts, streets and payouts must all agree."""
    pokerkit = pytest.importorskip("pokerkit")
    automations = tuple(a for a in pokerkit.Automation if a not in (
        pokerkit.Automation.CARD_BURNING, pokerkit.Automation.HOLE_DEALING,
        pokerkit.Automation.BOARD_DEALING, pokerkit.Automation.HOLE_CARDS_SHOWING_OR_MUCKING))
    rng = Random(7)
    showdowns = 0
    for number in range(400):
        deck, button = rng.sample(DECK, 9), number % 2
        # With unequal stacks PokerKit plays with both, and our table with the smaller one.
        stacks = {"full": (STACK, STACK), "any": (rng.randint(201, 3000), rng.randint(201, 3000)),
                  "blinds": (rng.randint(101, 260), rng.randint(101, 260))}[sizes]
        hand = Hand(deck, button, min(stacks))
        surplus = [had - min(stacks) for had in stacks]
        # PokerKit's player 0 is the big blind and player 1 the button.
        seat_of = (1 - button, button)
        other = pokerkit.NoLimitTexasHoldem.create_state(
            automations, True, 0, (50, 100), 100, (stacks[1 - button], stacks[button]), 2)
        for player in (0, 1, 0, 1):
            seat = seat_of[player]
            dealt = len(other.hole_cards[player])
            other.deal_hole(hand.holes[seat][dealt])
        while not hand.finished:
            view = hand.view()
            assert seat_of[other.actor_index] == view.seat
            assert other.checking_or_calling_amount == view.to_call
            low = other.min_completion_betting_or_raising_to_amount
            high = other.max_completion_betting_or_raising_to_amount
            if surplus[view.seat] and low is not None:  # more than the other player can call
                high -= surplus[view.seat]
                low = min(low, high)
            assert (low, high) == (view.min_raise_to, view.max_raise_to)
            assert sum(view.stacks) + view.pot == 2 * view.stack == 2 * min(stacks)
            action = random_action(view, rng)
            hand.act(action)
            if action.kind == "fold":
                other.fold()
            elif action.kind == "raise":
                # A raise that puts a shorter player all in must still be a full one there.
                other.complete_bet_or_raise_to(max(
                    action.raise_to, other.min_completion_betting_or_raising_to_amount))
            else:
                other.check_or_call()
            while other.can_burn_card() or other.can_show_or_muck_hole_cards():
                if other.can_show_or_muck_hole_cards():
                    other.show_or_muck_hole_cards(True)
                    continue
                other.burn_card("??")
                shown = len(other.board_cards)
                other.deal_board("".join(deck[4:][shown:max(3, shown + 1)]))
        assert not other.status
        showdowns += hand.folded is None
        assert [other.payoffs[p] for p in (0, 1)] == [hand.winnings()[s] for s in seat_of]
        assert sum(hand.winnings()) == 0
    assert showdowns > 50


def test_history_records_every_action():
    history = play([raise_to(300), CALL, CHECK]).history
    assert history[0] == PlayerActed(0, "preflop", raise_to(300), 250)
    assert history[1] == PlayerActed(1, "preflop", CALL, 200)
    assert history[2] == BoardDealt("flop", ("2c", "7d", "9h"))
    assert history[3] == PlayerActed(1, "flop", CHECK, 0)


# Short stacks

def short(stack, actions=(), button=0):
    hand = Hand(DECK_9, button, stack)
    for action in actions:
        hand.act(action)
    return hand


@pytest.mark.parametrize("stack", [1, 49, 50])
@pytest.mark.parametrize("button", [0, 1])
def test_a_stack_within_the_small_blind_is_all_in_at_once(stack, button):
    hand = short(stack, button=button)
    assert hand.finished and len(hand.board) == 5
    assert hand.contributed == [stack, stack]
    assert [event.street for event in hand.history] == ["flop", "turn", "river"]
    assert abs(hand.winnings()[0]) == stack


@pytest.mark.parametrize("stack", [51, 99, 100])
def test_a_big_blind_who_is_all_in_does_not_act(stack):
    view = short(stack).view()
    assert (view.to_call, view.can_raise, view.stack) == (stack - 50, False, stack)
    assert short(stack, [FOLD]).winnings() == (-50, 50)
    called = short(stack, [CALL])
    assert called.finished and called.contributed == [stack, stack] and len(called.board) == 5


def test_the_smallest_raise_is_capped_by_a_short_stack():
    view = short(130).view()
    assert (view.min_raise_to, view.max_raise_to) == (130, 130)
    hand = short(130, [CALL])
    assert hand.actor == 1 and hand.view().can_raise


@pytest.mark.parametrize("stack", [0, -5, 100.0, True, None])
def test_senseless_stacks_are_refused(stack):
    with pytest.raises(ValueError, match="stack"):
        short(stack)

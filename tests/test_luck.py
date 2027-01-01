from itertools import combinations
from random import Random

import pytest

from pokerbot.game.cards import DECK, compare
from pokerbot.game.table import CALL, CHECK, FOLD, STACK, Action, Hand
from pokerbot.measuring import luck
from pokerbot.measuring.luck import WEIGHTS, board_luck
from pokerbot.measuring.match import average_result

ALL_IN = Action("raise", STACK)
ACES_KINGS = tuple("As Ah Ks Kh".split())
QUIET = tuple("2c 7d 9h Js 3c".split())


def play(deck, actions, button=0, stack=STACK):
    hand = Hand(deck, button, stack)
    for action in actions:
        hand.act(action)
    return hand


def exact(holes, board):
    rest = [card for card in DECK if card not in holes[0] + holes[1] + board]
    results = [compare(*holes, board + cards) for cards in combinations(rest, 5 - len(board))]
    return sum(results) / len(results)


def test_a_hand_without_board_cards_has_no_board_luck():
    assert board_luck(play(ACES_KINGS + QUIET, [FOLD])) == 0


def test_an_unfinished_hand_is_refused():
    with pytest.raises(ValueError, match="not over"):
        board_luck(play(ACES_KINGS + QUIET, [CALL, CHECK]))


def test_an_all_in_before_the_flop_counts_as_its_average():
    for river, won in (("3c", STACK), ("Kc", -STACK)):
        hand = play((*ACES_KINGS, *QUIET[:4], river), [ALL_IN, CALL])
        assert hand.winnings()[0] == won
        # Aces win about 0.64 of a stack on average, whether or not they held up this time.
        assert won - board_luck(hand) == pytest.approx(0.64 * STACK, abs=0.07 * STACK)


@pytest.mark.parametrize("stack, actions", [
    (2000, [Action("raise", 2000), CALL]), (80, [CALL]), (30, [])])
def test_a_short_all_in_counts_as_its_average_too(stack, actions):
    hand = play(ACES_KINGS + QUIET, actions, stack=stack)
    assert hand.winnings()[0] == stack
    assert stack - board_luck(hand) == pytest.approx(0.64 * stack, abs=0.07 * stack)


@pytest.mark.parametrize("checks, street", [(0, "flop"), (2, "turn")])
def test_a_later_all_in_counts_as_its_exact_average(checks, street):
    """With 100 chips in each before that street, only the cards up to it get a weight."""
    hand = play(ACES_KINGS + QUIET, [CALL, CHECK] + [CHECK] * checks + [
        Action("raise", STACK - 100), CALL])
    holes, before = hand.holes, luck._average(hand, ())
    flop, turn = exact(holes, QUIET[:3]), exact(holes, QUIET[:4])
    early = 100 * WEIGHTS["flop"] * (flop - before)
    if street == "turn":
        early += 100 * WEIGHTS["turn"] * (turn - flop)
    average = {"flop": flop, "turn": turn}[street]
    assert hand.winnings()[0] - board_luck(hand) == pytest.approx(STACK * average - early)


def test_each_street_uses_the_chips_paid_before_it():
    bet = Action("raise", 300)
    hand = play(ACES_KINGS + QUIET, [CALL, CHECK, bet, CALL, bet, CALL, CHECK, CHECK])
    averages = [luck._average(hand, QUIET[:cards]) for cards in (0, 3, 4, 5)]
    flop, turn, river = (after - before for before, after in zip(averages, averages[1:]))
    assert board_luck(hand) == pytest.approx(
        100 * WEIGHTS["flop"] * flop + 400 * WEIGHTS["turn"] * turn + 700 * WEIGHTS["river"] * river)


def test_only_the_cards_that_came_count():
    """A fold on the flop hides the rest of the board, so it cannot matter."""
    actions = [CALL, CHECK, Action("raise", 100), FOLD]
    lucks = {board_luck(play((*ACES_KINGS, *QUIET[:3], *rest), actions))
             for rest in (("Js", "3c"), ("Kc", "Kd"))}
    assert len(lucks) == 1


def test_swapping_the_players_swaps_the_sign():
    rng = Random(5)
    for _ in range(5):
        deck = rng.sample(DECK, 9)
        swapped = deck[2:4] + deck[:2] + deck[4:]
        actions = [CALL] + [CHECK] * 7
        mine, theirs = board_luck(play(deck, actions)), board_luck(play(swapped, actions, 1))
        # Not exact, because each order of the hands tries its own boards before the flop.
        assert mine == pytest.approx(-theirs, abs=0.15 * 100 * WEIGHTS["flop"])


@pytest.mark.parametrize("shown", [3, 4])
def test_the_luck_of_every_possible_card_averages_to_zero(shown):
    """This is what makes the adjusted result fair."""
    holes, board = (ACES_KINGS[:2], ACES_KINGS[2:]), QUIET[:shown]
    rest = [card for card in DECK if card not in ACES_KINGS + board]
    after = [average_result(holes, (*board, card), Random(1), 1) for card in rest]
    assert sum(after) / len(after) == pytest.approx(average_result(holes, board, Random(1), 1))


def test_the_estimate_before_the_flop_does_not_know_the_flop(monkeypatch):
    """Two deals of the same hands get the same estimate, whatever comes."""
    seen = []

    def spy(holes, board, rng, boards):
        if not board:
            seen.append((rng.random(), boards))
        return 0.0

    monkeypatch.setattr(luck, "average_result", spy)
    for board in (QUIET, QUIET[::-1], tuple("4c 5c 6c 7c 8c".split())):
        board_luck(play(ACES_KINGS + board, [ALL_IN, CALL]))
    assert len(seen) == 3 and len(set(seen)) == 1


def test_results_keep_their_average_and_swing_less():
    """Random play over many deals, checked against the spread of what was taken out."""
    rng = Random(8)
    won, taken = [], []
    for number in range(1500):
        hand = Hand.deal(rng, number % 2)
        while not hand.finished:
            view = hand.view()
            action = rng.choices([view.passive, FOLD, ALL_IN], (12, bool(view.to_call), 1))[0]
            if action == ALL_IN:
                action = view.raise_to(view.max_raise_to) if view.can_raise else view.passive
            hand.act(action)
        won.append(hand.winnings()[0])
        taken.append(board_luck(hand))

    def spread(values):
        mean = sum(values) / len(values)
        return (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5

    assert abs(sum(taken) / 1500) < 3 * spread(taken) / 1500 ** 0.5
    assert spread([w - t for w, t in zip(won, taken)]) < 0.8 * spread(won)

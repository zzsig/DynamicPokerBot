import pytest

from pokerbot.game.cards import DECK, compare, hand_value, preflop_class


def test_deck():
    assert len(DECK) == len(set(DECK)) == 52


def test_hand_ranking_order():
    hands = ["As Kd 9h 7c 2s", "2s 2d 9h 7c 4s", "2s 2d 3h 3c 4s", "2s 2d 2h 7c 4s",
             "As 2d 3h 4c 5s", "2s 9s 4s 7s Js", "2s 2d 2h 3c 3s", "2s 2d 2h 2c 4s",
             "As 2s 3s 4s 5s"]
    values = [hand_value(tuple(hand.split())) for hand in hands]
    assert values == sorted(values) and len(set(values)) == len(values)


def test_compare():
    board = ("2c", "7d", "9h", "Js", "3c")
    assert compare(("As", "Ah"), ("Ks", "Kh"), board) == 1
    assert compare(("Ks", "Kh"), ("As", "Ah"), board) == -1
    assert compare(("As", "Kh"), ("Ad", "Kc"), board) == 0


@pytest.mark.parametrize("hole, name", [
    (("Kd", "Ad"), "AKs"), (("9c", "Th"), "T9o"), (("7c", "7h"), "77")])
def test_preflop_class(hole, name):
    assert preflop_class(hole) == preflop_class(hole[::-1]) == name

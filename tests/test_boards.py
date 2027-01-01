import numpy as np
import pytest

from pokerbot.boards import BoardTable, against, board_table, combo_index
from pokerbot.cards import CARD, COMBOS, compare
from pokerbot.opponents import strength

RIVER = ("2c", "7d", "9h", "Js", "3c")


def test_river_results_are_exact():
    table = board_table(RIVER)
    hole = ("As", "Jd")
    outcomes = table.outcomes(hole)
    for i, other in enumerate(COMBOS):
        if not set(other) & set(hole + RIVER):
            assert outcomes[i] == compare(hole, other, RIVER)


def test_hands_using_a_board_card_are_not_possible():
    table = board_table(RIVER)
    assert table.possible.sum() == 47 * 46 / 2
    assert not table.possible[combo_index(("2c", "As"))]


def test_order_runs_from_weakest_to_strongest():
    table = board_table(RIVER)
    assert (np.diff(table.strength[table.order]) >= 0).all()
    assert COMBOS[table.order[-1]] in {("Th", "8h"), ("8c", "Tc"), *(
        (a, b) for a, b in COMBOS if {a[0], b[0]} == {"T", "8"})}


def test_river_strength_is_the_share_of_hands_beaten():
    table = board_table(RIVER)
    for hole in (("As", "Ad"), ("4d", "5h"), ("Jc", "Kd")):
        # The table also counts hands that share a card with this one, so allow a little.
        assert table.strength[combo_index(hole)] == pytest.approx(strength(hole, RIVER), abs=0.03)


def test_preflop_equity_and_strength():
    table = board_table(())
    aces = table.outcomes(("As", "Ah"))
    assert aces[combo_index(("Kd", "Kc"))] == pytest.approx(0.64, abs=0.08)
    assert table.strength[combo_index(("As", "Ah"))] == table.strength.max()
    # Suits do not matter before the flop.
    assert table.strength[combo_index(("8s", "7s"))] == table.strength[combo_index(("8h", "7h"))]


def test_draws_count_on_the_flop():
    table = board_table(("As", "8s", "2d"))
    draw = table.outcomes(("Ks", "Qs"))[combo_index(("Ah", "4c"))]
    nothing = table.outcomes(("Kh", "Qd"))[combo_index(("Ah", "4c"))]
    assert nothing < -0.8 < -0.6 < draw < 0.2


def test_same_board_same_table():
    flop = ("As", "8s", "2d")
    assert board_table(flop) is board_table(flop[::-1])
    assert (BoardTable(flop).strength == BoardTable(flop).strength).all()


def test_strength_covers_the_whole_scale_on_every_street():
    for board in ((), ("As", "8s", "2d"), RIVER):
        table = board_table(board)
        assert table.strength.max() > 0.98
        assert table.strength[table.possible].mean() == pytest.approx(0.5, abs=0.001)


def test_only_hands_without_a_shared_card_can_meet():
    hands = COMBOS[::7]
    high, low = np.array([[CARD[a], CARD[b]] for a, b in hands]).T
    reach = np.random.default_rng(1).random(len(hands))
    expected = [sum(chance for chance, other in zip(reach, hands) if not set(hand) & set(other))
                for hand in hands]
    assert against(high, low, reach) == pytest.approx(expected)

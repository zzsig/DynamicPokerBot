"""The solver for one exact turn or river situation."""

from itertools import combinations
from random import Random

import numpy as np
import pytest

from pokerbot.cards import COMBOS, DECK, compare
from pokerbot.solver import (
    ACTS, CALL_MOVE, FOLD_MOVE, FOLDED, RIVER_COMES, SHOWDOWN, Sizes, Solution, build,
)
from pokerbot.table import CALL, CHECK, FOLD, STACK, Action, Hand

RIVER = ("As", "Kd", "7c", "7h", "2s")
TURN = RIVER[:4]
CHECK_ONLY = Sizes((), (), 0, all_in_from=0)  # all in stays possible
ONE_BET = Sizes((1.0,), (), 1)
MANY = Sizes((0.33, 0.75, 1.5), (1.0,), 3)


def only(*hands):
    """A range of exactly these hands, given as (cards, weight)."""
    result = np.zeros(len(COMBOS))
    for cards, weight in hands:
        result[COMBOS.index(tuple(sorted((cards[:2], cards[2:]), key=DECK.index)))] = weight
    return result


def number(cards):
    return int(np.flatnonzero(only((cards, 1)))[0])


def some_ranges(seed=1):
    return np.random.default_rng(seed).random((2, len(COMBOS)))


# The betting.

@pytest.mark.parametrize("seed", range(40))
def test_the_betting_follows_the_rules_of_the_table(seed):
    rng = Random(seed)
    level, button = rng.choice([100, 350, 1500, 4000, 9000]), rng.randrange(2)
    hand = Hand.deal(rng, button)
    if level > 100:
        hand.act(Action("raise", level))
    hand.act(CALL)
    if level == 100:
        hand.act(CHECK)
    while hand.street != "turn":
        hand.act(CHECK)
    node = build(level, 1 - button, MANY, MANY)
    while not hand.finished:
        if node.kind == RIVER_COMES:
            node = node.river
        view = hand.view()
        assert (node.kind, node.player, node.put_in) == (ACTS, view.seat, view.contributed)
        assert (FOLD_MOVE in node.moves) == bool(view.to_call)
        raises = [move for move in node.moves if move > 0]
        if view.can_raise:
            assert max(raises) == view.max_raise_to and min(raises) >= view.min_raise_to
        else:
            assert not raises
        move = rng.choice(node.moves)
        hand.act(FOLD if move == FOLD_MOVE else view.passive if move == CALL_MOVE
                 else Action("raise", move))
        node = node.children[node.moves.index(move)]
    if hand.folded is not None:
        assert (node.kind, node.player) == (FOLDED, hand.folded)
    else:
        assert node.kind == SHOWDOWN
    assert min(node.put_in) == min(hand.contributed)


def test_sizes_are_shares_of_the_pot_and_big_ones_become_all_in():
    root = build(1000, 0, Sizes((0.5, 1.0, 3.5), (1.0,), 2))
    assert root.moves == (CALL_MOVE, 1000, 2000, 9000)  # 3.5 pots is 7,000 of 9,000 left
    after_bet = root.children[1]
    assert after_bet.moves == (FOLD_MOVE, CALL_MOVE, 1000 + 4000, 9000)
    assert after_bet.children[2].moves == (FOLD_MOVE, CALL_MOVE, 9000)  # no raises left


def test_small_bets_are_moved_up_to_the_smallest_legal_one():
    root = build(100, 0, Sizes((0.1,), (0.1,), 2))
    assert root.moves[1] == 100
    assert root.children[1].moves[2] == 200


def test_extra_bets_are_added_only_where_asked():
    root = build(1000, 0, ONE_BET, extra={(CALL_MOVE,): (700,)})
    assert root.moves == (CALL_MOVE, 2000, 9000)
    assert root.children[0].moves == (CALL_MOVE, 700, 2000, 9000)


# The results.

def brute_force(board, mine, theirs):
    """The average result of one range against another when nobody bets."""
    total = weight = 0.0
    for i in np.flatnonzero(mine):
        for j in np.flatnonzero(theirs):
            if set(COMBOS[i]) & set(COMBOS[j]):
                continue
            rest = [c for c in DECK if c not in {*COMBOS[i], *COMBOS[j], *board}]
            runs = list(combinations(rest, 5 - len(board)))
            result = sum(compare(COMBOS[i], COMBOS[j], (*board, *run)) for run in runs)
            total += mine[i] * theirs[j] * result / len(runs)
            weight += mine[i] * theirs[j]
    return total / weight


@pytest.mark.parametrize("board", [TURN, RIVER])
def test_showdowns_match_comparing_every_pair_of_hands(board):
    rng = np.random.default_rng(3)
    ranges = np.zeros((2, len(COMBOS)))
    free = [i for i, hole in enumerate(COMBOS) if not set(hole) & set(board)]
    for row in ranges:
        row[rng.choice(free, 25, replace=False)] = rng.random(25)
    # Fix both players to checking everything down.
    sizes = CHECK_ONLY
    root = build(500, 0, sizes, sizes if len(board) == 4 else None)
    always_check = np.tile([1.0, 0.0], (len(COMBOS), 1))
    locks = {(): always_check, (CALL_MOVE,): always_check}
    if len(board) == 4:  # nothing can be bet on the river if all is in, so go all in and call
        bets, calls = np.tile([0.0, 1.0], (len(COMBOS), 1)), np.tile([0.0, 1.0], (len(COMBOS), 1))
        locks = {(): bets, (9500,): calls}
    solution = Solution(board, root, ranges, 1, locks=locks, keep_rivers=True)
    amount = 500 if len(board) == 5 else STACK
    expected = amount * brute_force(board, *ranges)
    assert solution.value(0) == pytest.approx(expected, abs=0.01 * amount)
    assert solution.value(1) == pytest.approx(-expected, abs=0.01 * amount)


def test_bluffs_and_calls_have_the_known_right_frequencies():
    # Seat 0 has the best hand or nothing, and seat 1 a hand in between. All in is 9,000 into a
    # pot of 2,000, so seat 1 calls 2 / 11 of the time and 9 / 20 of the bets are bluffs.
    board = ("Ah", "Kh", "8c", "5d", "2s")
    ranges = [only(("AcAd", 1), ("JcTd", 1)), only(("KcQd", 1))]
    solution = Solution(board, build(1000, 0, CHECK_ONLY), ranges, 3000)
    first = solution.strategy(())
    assert first[number("AcAd"), 1] == pytest.approx(1, abs=0.01)
    assert first[number("JcTd"), 1] == pytest.approx(9 / 11, abs=0.02)
    reply = solution.strategy((9000,))
    assert reply[number("KcQd"), 1] == pytest.approx(2 / 11, abs=0.02)
    assert solution.value(0) == pytest.approx(1000 * 9 / 11, abs=15)


@pytest.mark.parametrize("level", [300, 3000])
def test_more_rounds_leave_less_to_gain_on_the_river(level):
    root = build(level, 0, MANY)
    gains = [Solution(RIVER, root, some_ranges(), rounds).gain() / (2 * level)
             for rounds in (30, 300)]
    assert 0 <= gains[1] < 0.01 < gains[0]


def test_the_turn_solution_leaves_little_to_gain():
    root = build(2000, 1, ONE_BET, ONE_BET)
    few, many = (Solution(TURN, root, some_ranges(), rounds, 12, keep_rivers=True)
                 for rounds in (20, 160))
    assert 0 <= many.gain() / 4000 < 0.02 < few.gain() / 4000
    assert many.value(0) == pytest.approx(-many.value(1), abs=1)


def test_the_strategy_is_a_probability_for_each_move_and_repeats_exactly():
    root = build(2000, 0, ONE_BET, ONE_BET)
    first, second = (Solution(TURN, root, some_ranges(), 12) for _ in range(2))
    for path in ((), (CALL_MOVE,), (4000,)):
        table = first.strategy(path)
        possible = np.array([not set(hole) & set(TURN) for hole in COMBOS])
        assert table[possible].sum(axis=1) == pytest.approx(1)
        assert not table[~possible].any()
        assert (table >= 0).all()
        assert (table == second.strategy(path)).all()


def test_a_fixed_strategy_stays_fixed_and_the_other_player_uses_it():
    root = build(1000, 0, ONE_BET)
    free = Solution(RIVER, root, some_ranges(), 300)
    never_fold = np.zeros((len(COMBOS), 3))
    never_fold[:, 1] = 1
    path = (2000,)
    assert root.children[1].moves == (FOLD_MOVE, CALL_MOVE, 9000)
    fixed = Solution(RIVER, root, some_ranges(), 300, locks={path: never_fold})
    assert (fixed.strategy(path) == never_fold).all()
    assert fixed.value(0) > free.value(0) + 20
    weak = number("4c3d")  # nothing to bluff for any more
    assert fixed.strategy(())[weak, 1] < 0.02


def test_what_cannot_be_solved_is_refused():
    root = build(1000, 0, ONE_BET)
    with pytest.raises(ValueError, match="turn and the river"):
        Solution(RIVER[:3], root, some_ranges(), 1)
    with pytest.raises(ValueError, match="no possible hand"):
        Solution(RIVER, root, [only(("AsAc", 1)), some_ranges()[0]], 1)
    with pytest.raises(ValueError, match="wrong shape"):
        Solution(RIVER, root, some_ranges(), 1, locks={(): np.zeros((5, 3))})
    with pytest.raises(ValueError, match="no card to come"):
        Solution(RIVER, build(1000, 0, ONE_BET, ONE_BET), some_ranges(), 1)
    with pytest.raises(ValueError, match="needs the river.s"):
        Solution(TURN, root, some_ranges(), 1)
    with pytest.raises(ValueError, match="keep_rivers"):
        Solution(TURN, build(1000, 0, ONE_BET, ONE_BET), some_ranges(), 1).gain()


def test_a_missing_c_part_is_explained(monkeypatch):
    monkeypatch.setattr("pokerbot.solver._library", None)
    with pytest.raises(RuntimeError, match="C compiler"):
        Solution(RIVER, build(1000, 0, ONE_BET), some_ranges(), 1)

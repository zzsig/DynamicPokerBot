"""The solver for the betting on one exact flop."""

import ctypes
import importlib.util
import tracemalloc
from itertools import combinations
from random import Random

import eval7
import numpy as np
import pytest

from pokerbot import flop
from pokerbot.cards import COMBOS, DECK, EVAL7, compare
from pokerbot.flop import GROUPS, FlopSolution, build_flop
from pokerbot.solver import (
    ACTS, CALL_MOVE, FOLD_MOVE, FOLDED, RIVER_COMES, SHOWDOWN, Sizes)
from pokerbot.table import CALL, CHECK, FOLD, STACK, Action, Hand

FLOP = ("Jc", "Th", "8h")
NEVER = Sizes((), (), 0, all_in_until=0)
ONE_BET = Sizes((1.0,), (), 1, all_in_until=0)
MANY = Sizes((0.33, 0.75), (1.0,), 2, all_in_until=4)


def number(cards):
    return COMBOS.index(tuple(sorted((cards[:2], cards[2:]), key=DECK.index)))


def only(*hands):
    """A range of exactly these hands, given as (cards, weight)."""
    result = np.zeros(len(COMBOS))
    for cards, weight in hands:
        result[number(cards)] = weight
    return result


def some_ranges(seed=1):
    return np.random.default_rng(seed).random((2, len(COMBOS)))


def always(column, moves):
    return np.eye(moves)[[column] * len(COMBOS)]


def average_result(mine, theirs, board):
    """Over every turn and river card, for the first of two hands."""
    used = {*mine, *theirs, *board}
    rest = [card for card in DECK if card not in used]
    results = [compare(mine, theirs, board + runout) for runout in combinations(rest, 2)]
    return sum(results) / len(results)


# The betting.

@pytest.mark.parametrize("seed", range(20))
def test_the_betting_follows_the_rules_of_the_table(seed):
    rng = Random(seed)
    level, button = rng.choice([100, 350, 1500, 4000, 9000]), rng.randrange(2)
    hand = Hand.deal(rng, button)
    if level > 100:
        hand.act(Action("raise", level))
    hand.act(CALL)
    if level == 100:
        hand.act(CHECK)
    node = build_flop(level, 1 - button, MANY, Sizes((0.5,), (1.0,), 2), Sizes((0.1, 2.0), (), 1))
    while not hand.finished:
        if node.kind == RIVER_COMES:
            node = node.river
        view = hand.view()
        assert (node.kind, node.player, node.put_in) == (ACTS, view.seat, view.contributed)
        assert (FOLD_MOVE in node.moves) == bool(view.to_call)
        raises = [move for move in node.moves if move > 0]
        assert not raises or (view.can_raise and min(raises) >= view.min_raise_to
                              and max(raises) <= view.max_raise_to)
        move = rng.choice([move for move in node.moves if move != FOLD_MOVE])
        hand.act(view.passive if move == CALL_MOVE else Action("raise", move))
        node = node.children[node.moves.index(move)]
    assert node.kind == SHOWDOWN and min(node.put_in) == min(hand.contributed)


def test_every_street_has_its_own_sizes_and_extra_bets_go_on_the_flop():
    root = build_flop(500, 0, Sizes((0.5,), (), 1), Sizes((1.0,), (), 1), Sizes((2.0,), (), 1),
                      {(CALL_MOVE,): (777,)})
    assert root.moves == (CALL_MOVE, 500, STACK - 500)
    assert root.children[0].moves == (CALL_MOVE, 500, 777, STACK - 500)
    turn = root.children[0].children[0].river
    assert turn.moves == (CALL_MOVE, 1000, STACK - 500)
    assert turn.children[0].children[0].river.moves == (CALL_MOVE, 2000, STACK - 500)


@pytest.mark.parametrize("lanes", [1, 8, 16])
def test_the_arrays_describe_the_whole_betting(lanes):
    """Walk through the arrays and the nodes side by side."""
    root = build_flop(1000, 1, MANY, MANY, MANY)
    layout = flop._lay_out(root, lanes)
    ends = set()

    def follow(node, rows, row, slots, amounts=None):
        kind, player, child, count, slot, amount = rows[row]
        assert (player, count) == (node.player, len(node.children))
        amount = amount if amounts is None else amounts[row]
        assert amount == min(node.put_in)
        if node.kind == RIVER_COMES or (node.kind == SHOWDOWN and slots is not None):
            return child
        assert kind == node.kind
        if node.children:
            slots.update(range(slot, slot + count))
        return None if node.children else child

    def river(node, place):
        block, lane = divmod(place, lanes)
        ends.add(place)
        start, end = layout.river_starts[block:block + 2]
        rows, amounts = layout.river[start:end], layout.river_amounts[start:end, lane]
        waiting = [(node.river or node, 0)]
        while waiting:
            node, row = waiting.pop()
            kind, player, child, count, slot, _ = rows[row]
            assert (kind, player, count) == (node.kind, node.player, len(node.children))
            assert amounts[row] == min(node.put_in)
            if count:
                river_slots.setdefault(block, set()).update(range(slot, slot + count))
            waiting += [(after, child + i) for i, after in enumerate(node.children)]

    def turn(node, betting):
        start = layout.turn_starts[betting]
        waiting = [(node.river or node, 0)]
        while waiting:
            node, row = waiting.pop()
            place = follow(node, layout.turn[start:], row, turn_slots)
            if node.kind in (RIVER_COMES, SHOWDOWN):
                river(node, place)
            waiting += [(after, layout.turn[start + row][2] + i)
                        for i, after in enumerate(node.children)]

    flop_slots, turn_slots, river_slots = set(), set(), {}
    waiting = [(root, 0)]
    while waiting:
        node, row = waiting.pop()
        betting = follow(node, layout.flop, row, flop_slots)
        if node.kind in (RIVER_COMES, SHOWDOWN):
            assert layout.flop[row][0] == RIVER_COMES
            turn(node, betting)
        waiting += [(after, layout.flop[row][2] + i) for i, after in enumerate(node.children)]
    # Every row of regrets belongs to something, and no two blocks share one.
    together = [slot for slots in river_slots.values() for slot in slots]
    assert [flop_slots, turn_slots, set(together)] == [set(range(n)) for n in layout.slots]
    assert len(together) == len(set(together))
    assert layout.flop[layout.flop[:, 0] == FOLDED].size and len(ends) > 10


# The cards.

@pytest.mark.parametrize("board", [FLOP, ("7c", "7d", "2h"), ("Qs", "9s", "4s")])
def test_river_groups_follow_the_strength_of_the_hands(board):
    weights = np.random.default_rng(1).random(len(COMBOS)) + 0.1
    cards = flop._prepare(board, weights)
    left = [card for card in DECK if card not in board]
    assert [COMBOS[i] for i in cards.combos] == [c for c in COMBOS if not set(c) & set(board)]
    for turn, river in ((0, 5), (5, 0), (48, 20), (13, 14)):
        groups = cards.groups[turn, river]
        shared = [EVAL7[card] for card in (*board, left[turn], left[river])]
        found = {}
        for group, combo in zip(groups, cards.combos):
            hole = COMBOS[combo]
            possible = left[turn] not in hole and left[river] not in hole
            assert possible == (group != GROUPS - 1)
            if possible:
                value = eval7.evaluate([*shared, EVAL7[hole[0]], EVAL7[hole[1]]])
                assert found.setdefault(value, group) == group  # equal hands stay together
        in_order = [found[value] for value in sorted(found)]
        assert in_order == sorted(in_order)
        # Each group covers an equal part of the hands' total weight, and equal hands go where
        # the middle of them belongs.
        possible = cards.combos[groups < GROUPS - 1]
        values = np.array([eval7.evaluate([*shared, *(EVAL7[card] for card in COMBOS[i])])
                           for i in possible])
        weight = weights[possible] / weights[possible].sum()
        for value, group in found.items():
            middle = weight[values < value].sum() + weight[values == value].sum() / 2
            assert group == min(int(middle * (GROUPS - 1)), GROUPS - 2)
    for turn in (0, 48):
        assert cards.alive[turn].tolist() == [left[turn] not in COMBOS[i] for i in cards.combos]


def test_river_cards_that_do_the_same_are_of_one_kind():
    board, turn = ("Ks", "8s", "3d"), "2c"
    # Players who like high and suited cards, so that flushes matter.
    weights = np.array([DECK.index(a) + DECK.index(b) + 100 * (a[1] == b[1]) for a, b in COMBOS])
    cards = flop._prepare(board, weights)
    left = [card for card in DECK if card not in board]
    kinds = flop._river_kinds(cards.groups, weights[cards.combos], 6)
    kind = dict(zip(left, kinds[left.index(turn)].tolist()))
    assert set(kind.values()) == set(range(6))
    for rank in "4567JQA":  # without a third spade the suit does not matter
        assert kind[rank + "c"] == kind[rank + "d"] == kind[rank + "h"]
    spades = {kind[card] for card in left if card[1] == "s"}
    others = {kind[card] for card in left if card[1] != "s" and card != turn}
    assert not spades & others
    assert not flop._river_kinds(cards.groups, weights[cards.combos], 1).any()


# The solutions.

@pytest.mark.parametrize("mine, theirs", [("AsAd", "KsQs"), ("7h6h", "JhJd"), ("AcKc", "AdKd")])
def test_checking_to_the_end_matches_dealing_every_card(mine, theirs):
    root = build_flop(500, 0, NEVER, NEVER, NEVER)
    ranges = [only((mine, 1)), only((theirs, 1))]
    solution = FlopSolution(FLOP, root, ranges, 1, keep_later=True)
    expected = 500 * average_result((mine[:2], mine[2:]), (theirs[:2], theirs[2:]), FLOP)
    # The only difference is that every other hand keeps a tiny chance.
    assert solution.value(0) == pytest.approx(expected, abs=4)
    assert solution.value(1) == pytest.approx(-expected, abs=4)


def test_an_all_in_on_the_flop_is_worth_the_average_over_the_cards_to_come():
    root = build_flop(500, 0, Sizes((), (), 0), NEVER, NEVER)
    assert root.moves == (CALL_MOVE, STACK - 500)
    locks = {(): always(1, 2), (STACK - 500,): always(1, 2)}
    ranges = [only(("7h6h", 1)), only(("JhJd", 1))]
    solution = FlopSolution(FLOP, root, ranges, 1, locks=locks, keep_later=True)
    expected = STACK * average_result(("7h", "6h"), ("Jh", "Jd"), FLOP)
    assert solution.value(0) == pytest.approx(expected, abs=80)


def test_a_fold_wins_what_the_other_player_put_in():
    root = build_flop(500, 0, ONE_BET, NEVER, NEVER)
    locks = {(): always(1, 2), (1000,): always(0, 2)}  # bet, then fold
    solution = FlopSolution(FLOP, root, some_ranges(), 1, locks=locks, keep_later=True)
    assert solution.value(0) == pytest.approx(500, rel=1e-3)
    assert solution.value(1) == pytest.approx(-500, rel=1e-3)


def test_bluffs_and_calls_have_the_known_right_frequencies():
    # Seat 0 has four kings or nothing, and seat 1 has aces, which the cards to come cannot change.
    # A pot-sized bet is called half of the time, and a third of the bets are bluffs.
    board = ("Ks", "Kh", "Kd")
    ranges = [only(("Kc4c", 1), ("3c2d", 1)), only(("AhAs", 1))]
    root = build_flop(1000, 0, ONE_BET, NEVER, NEVER)
    solution = FlopSolution(board, root, ranges, 1500)
    first, reply = solution.strategy(()), solution.strategy((2000,))
    assert first[number("Kc4c"), 1] == pytest.approx(1, abs=0.01)
    assert first[number("3c2d"), 1] == pytest.approx(1 / 2, abs=0.03)
    assert reply[number("AhAs"), 1] == pytest.approx(1 / 2, abs=0.03)


def test_more_rounds_leave_less_to_gain():
    root = build_flop(2000, 1, ONE_BET, ONE_BET, ONE_BET)
    few, many = (FlopSolution(FLOP, root, some_ranges(), rounds, keep_later=True)
                 for rounds in (30, 300))
    # The opponent measured here knows which river card came and not only its kind, so this stays
    # well above zero.
    assert 0 <= many.gain() / 4000 < 0.15 < few.gain() / 4000
    assert many.value(0) == pytest.approx(-many.value(1), abs=0.02 * 4000)


def test_a_solution_keeps_only_what_play_needs():
    # The bot remembers several solutions, and solving takes over 100 MB.
    root = build_flop(300, 0, ONE_BET, ONE_BET, ONE_BET)
    tracemalloc.start()
    try:
        solution = FlopSolution(FLOP, root, some_ranges(), 1)
        kept, most = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert solution.strategy(()).shape == (len(COMBOS), 2)
    assert kept < 1e6 < 1e7 < most


def test_many_bet_sizes_fit():
    many = tuple(np.arange(1, 13) / 10)
    root = build_flop(300, 0, Sizes(many, many, 2), Sizes(many, (), 1, 0.67, 0), ONE_BET)
    solution = FlopSolution(FLOP, root, some_ranges(), 1, threads=2)
    assert len(root.moves) == 14 and len(flop._in_order(root)) > 500
    assert solution.strategy(())[number("AsAd")].sum() == pytest.approx(1)


def test_the_strategy_repeats_exactly_with_any_number_of_threads():
    root = build_flop(2000, 0, ONE_BET, ONE_BET, ONE_BET)
    one, three = (FlopSolution(FLOP, root, some_ranges(), 10, threads=threads)
                  for threads in (1, 3))
    possible = np.array([not set(hole) & set(FLOP) for hole in COMBOS])
    for path in ((), (CALL_MOVE,), (4000,)):
        table = one.strategy(path)
        assert table[possible].sum(axis=1) == pytest.approx(1)
        assert not table[~possible].any() and (table >= 0).all()
        assert (table == three.strategy(path)).all()


def test_a_fixed_strategy_stays_fixed_and_the_other_player_uses_it():
    root = build_flop(1000, 0, ONE_BET, NEVER, NEVER)
    never_fold = always(1, 2)
    fixed, free = (FlopSolution(FLOP, root, some_ranges(), 200, locks=locks, keep_later=True)
                   for locks in ({(2000,): never_fold}, {}))
    assert (fixed.strategy((2000,)) == never_fold).all()
    assert fixed.value(0) > free.value(0) + 50
    strong = number("JhJd")  # better to bet than to wait for a bet, if it is always called
    assert fixed.strategy(())[strong, 1] > 0.98 > free.strategy(())[strong, 1]


def test_what_cannot_be_solved_is_refused():
    root = build_flop(1000, 0, ONE_BET, NEVER, NEVER)
    with pytest.raises(ValueError, match="Only the flop"):
        FlopSolution((*FLOP, "2c"), root, some_ranges(), 1)
    with pytest.raises(ValueError, match="no possible hand"):
        FlopSolution(FLOP, root, [only(("JcAc", 1)), some_ranges()[0]], 1)
    with pytest.raises(ValueError, match="wrong shape"):
        FlopSolution(FLOP, root, some_ranges(), 1, locks={(): np.zeros((5, 2))})
    with pytest.raises(ValueError, match="keep"):
        FlopSolution(FLOP, root, some_ranges(), 1).gain()


def test_a_missing_or_outdated_c_part_is_not_loaded(monkeypatch):
    path = importlib.util.find_spec("pokerbot._flop").origin
    assert flop.load_library(path) is not None
    assert flop.load_library(None) is None
    assert flop.load_library(importlib.util.find_spec("pokerbot._solver").origin) is None

    class Changed(ctypes.Structure):
        _fields_ = [*flop._Problem._fields_, ("new", ctypes.c_int64)]

    monkeypatch.setattr(flop, "_Problem", Changed)
    assert flop.load_library(path) is None


def test_a_missing_c_part_is_explained(monkeypatch):
    monkeypatch.setattr("pokerbot.flop._library", None)
    with pytest.raises(RuntimeError, match="pip install"):
        FlopSolution(FLOP, build_flop(1000, 0, ONE_BET, NEVER, NEVER), some_ranges(), 1)


def test_workers_use_one_thread_each(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 5)
    assert flop.usable_threads() == 5
    monkeypatch.setattr("multiprocessing.parent_process", lambda: object())
    assert flop.usable_threads() == 1

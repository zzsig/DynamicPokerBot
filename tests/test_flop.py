"""The solver for the betting on one exact flop."""

import ctypes
import importlib.util
import tracemalloc
from collections import Counter, defaultdict
from itertools import combinations
from random import Random

import eval7
import numpy as np
import pytest

from pokerbot import flop
from pokerbot.boards import board_table
from pokerbot.cards import COMBOS, DECK, EVAL7, compare
from pokerbot.flop import GROUPS, FlopSolution, build_flop
from pokerbot.solver import (
    ACTS, CALL_MOVE, FOLD_MOVE, FOLDED, RIVER_COMES, SHOWDOWN, BotSizes, Sizes)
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
    stack = rng.choice([STACK, level + 20, level + 700, 2 * level])
    hand = Hand.deal(rng, button, min(stack, STACK))
    if level > 100:
        hand.act(Action("raise", level))
    hand.act(CALL)
    if level == 100:
        hand.act(CHECK)
    node = build_flop(level, 1 - button, MANY, Sizes((0.5,), (1.0,), 2), Sizes((0.1, 2.0), (), 1),
                      stack=min(stack, STACK))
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


def test_river_cards_are_with_the_kind_they_are_closest_to():
    weights = np.random.default_rng(1).random(len(COMBOS)) + 0.1
    cards = flop._prepare(FLOP, weights)
    weights = weights[cards.combos]
    kinds = flop._river_kinds(cards.groups, weights, 6)
    fitting = []
    for turn in range(49):
        rivers = np.delete(np.arange(49), turn)
        places = np.ma.masked_equal(cards.groups[turn, rivers].astype(float), GROUPS - 1)
        change = (places - places.mean(axis=0)).filled(0) * np.sqrt(weights)
        mine = kinds[turn, rivers]
        centers = np.array([change[mine == kind].mean(axis=0) for kind in range(6)])
        apart = ((change[:, None] - centers) ** 2).sum(axis=2)
        fitting.append(apart.argmin(axis=1) == mine)
    assert np.mean(fitting) > 0.999


# The solutions.

class Plain:
    """The method of the C part in plain Python, for the cards and hand groups of `solution`.

    Every table belongs to one place: the flop, a turn card, or a turn card and a kind of river.
    `reach` is how likely the other player is to hold each hand and to have played this way.
    `habits` has the share of the play that follows a habit, and the habit, by place and path.
    """

    def __init__(self, solution, root, rounds, turn_cards, river_cards, habits=None):
        self.habits = habits or {}
        self.root, self.cards = root, solution._cards
        self.kinds, self.ranges = solution._arrays["kinds"], solution._ranges.astype(float)
        self.locks = {path: table[self.cards.combos].T for path, table in solution._locks.items()}
        self.regrets, self.sums, self.visits = defaultdict(dict), defaultdict(dict), Counter()
        turns, rivers = solution._turn_order, [list(order) for order in solution._river_order]
        self.dealt = list(turns), list(map(list, rivers))
        position = 0
        for _ in range(rounds):
            self.plan = []
            for turn in np.take(turns, range(position, position + turn_cards), mode="wrap"):
                self.plan.append((turn, rivers[turn][:river_cards]))
                rivers[turn] = rivers[turn][river_cards:] + rivers[turn][:river_cards]
            position += turn_cards
            self.age("flop")
            for turn, now in self.plan:
                self.age(turn)
                for kind in {self.kinds[turn, river] for river in now}:
                    self.age((turn, kind))
            for self.me in (0, 1):
                self.on_flop("learn")

    def age(self, place):
        visit = self.visits[place]
        self.visits[place] += 1
        for table in self.regrets[place].values():
            table *= np.where(table > 0, visit**1.5 / (visit**1.5 + 1), 0.5)
        for table in self.sums[place].values():
            table *= (visit / (visit + 1)) ** 2

    def values(self, me, mode):
        self.me, self.plan = me, [(turn, self.dealt[1][turn]) for turn in self.dealt[0]]
        return self.on_flop(mode)

    def on_flop(self, mode):
        return self.walk(self.root, (), "flop", self.ranges[1 - self.me], mode, self.after_flop)

    def walk(self, node, before, place, reach, mode, ending):
        """What `me` wins with each hand. `before` is the betting on earlier streets."""
        if node.kind != ACTS:
            return ending(node, before, reach, mode)
        path, shape = (*before, node.path), (len(node.moves), len(reach))
        regrets, sums = (tables[place].setdefault(path, np.zeros(shape))
                         for tables in (self.regrets, self.sums))
        weights = np.maximum(regrets if mode == "learn" else sums, 0)
        total = weights.sum(axis=0)
        shares = np.where(total > 0, weights / np.where(total > 0, total, 1), 1 / len(weights))
        fixed = place == "flop" and node.path in self.locks
        if fixed:
            shares = self.locks[node.path]
        share, habit = self.habits.get((place, path), (0, 0)) if mode == "learn" else (0, 0)
        if node.player != self.me:
            shares = (1 - share) * shares + share * habit
            if mode == "learn":
                sums += reach * shares
            return sum(self.walk(child, before, place, reach * share, mode, ending)
                       for child, share in zip(node.children, shares))
        below = np.array([self.walk(child, before, place, reach, mode, ending)
                          for child in node.children])
        if mode == "best" and not fixed:
            return below.max(axis=0)
        value = (shares * below).sum(axis=0)
        if mode == "learn" and not fixed:
            regrets += below - value
        return (1 - share) * value + (share * habit * below).sum(axis=0)

    def fold(self, node):
        return min(node.put_in) * (-1 if node.player == self.me else 1)

    def sharing(self, reach):
        """The chance of all hands that share a card with each hand, which counts itself twice."""
        by_card = np.bincount(self.cards.cards.ravel(), np.repeat(reach, 2), len(DECK))
        return by_card[self.cards.cards].sum(axis=1)

    def after_flop(self, node, before, reach, mode):
        if node.kind == FOLDED:
            return self.fold(node) * (reach.sum() - self.sharing(reach) + reach)
        total = 0
        for turn, rivers in self.plan:
            def after_turn(node, before, reach, mode):
                return self.after_turn(turn, rivers, node, before, reach, mode)
            alive = self.cards.alive[turn]
            total += alive * self.walk(node.river or node, (*before, node.path), turn,
                                       reach * alive, mode, after_turn)
        return total / len(self.plan) * 49 / 45

    def after_turn(self, turn, rivers, node, before, reach, mode):
        everyone, sharing = reach.sum(), self.sharing(reach)
        fitting = everyone - sharing + reach
        if node.kind == FOLDED:
            return self.fold(node) * fitting
        if not everyone:
            return fitting
        total = 0
        for river in rivers:
            groups = self.cards.groups[turn, river]
            grouped = np.bincount(groups, reach, GROUPS)
            grouped[-1] = 0  # these hands are impossible now
            values = self.walk(node.river or node, (*before, node.path),
                               (turn, self.kinds[turn, river]), grouped, mode, self.after_river)
            values[-1] = 0
            total += values[groups]
        return (total / len(rivers) * 48 / 44
                * fitting / everyone * (1 - sharing / everyone / 44))

    def after_river(self, node, before, reach, mode):
        if node.kind == FOLDED:
            return np.full(GROUPS, self.fold(node) * reach.sum())
        below = np.cumsum(reach) - reach
        return min(node.put_in) * (2 * below + reach - reach.sum())


@pytest.mark.parametrize("fixed", [False, True])
def test_the_c_part_follows_the_method_exactly(fixed):
    # Each round has every turn card, and more river cards than there are kinds of them.
    rounds, turn_cards, river_cards = 3, 49, 8
    root = build_flop(4000, 0, ONE_BET, ONE_BET, ONE_BET)
    chances = np.random.default_rng(6).random(len(COMBOS))
    locks = {(6000,): np.stack([chances, 1 - chances], axis=1)} if fixed else {}
    solution = FlopSolution(FLOP, root, some_ranges(), rounds, turn_cards, river_cards,
                            locks=locks, keep_later=True)
    plain = Plain(solution, root, rounds, turn_cards, river_cards)
    for path in ((), (CALL_MOVE,), (6000,), (CALL_MOVE, 6000)):
        sums = plain.sums["flop"][path,] + 1e-12
        found = solution.strategy(path)[solution._cards.combos].T
        assert found == pytest.approx(sums / sums.sum(axis=0), abs=1e-4)
    for seat in (0, 1):
        for mode in ("average", "best"):
            # Rounding can decide a choice between two equally good moves, which changes a few hands.
            apart = solution._hand_values(seat, mode == "best") - plain.values(seat, mode)
            assert abs(apart).mean() < 0.2 and abs(apart).max() < 5


@pytest.mark.parametrize("player", [0, 1])
@pytest.mark.parametrize("level, paths, limit, chips", [
    (4000, ((), (CALL_MOVE,), (6000,), (CALL_MOVE, 6000)), 1e-5, 0.01),
    # With less in the pot, a bet on the flop leaves chips for the turn. There a rounding difference
    # can decide what a hand does next when two moves are equally good.
    (1000, ((), (CALL_MOVE,), (2000,), (CALL_MOVE, 2000)), 0.005, 5)])
def test_the_c_part_follows_habits_exactly(player, level, paths, limit, chips):
    # Every situation on the flop and on each turn card gets a habit of its own.
    rounds, turn_cards, river_cards = 3, 49, 8
    root = build_flop(level, 0, ONE_BET, ONE_BET, ONE_BET)
    situation, rng = (FLOP, root, some_ranges(), rounds, turn_cards, river_cards), Random(2)
    noise, expected = np.random.default_rng(2), {}

    def ask(node, before, chances, strength):
        share, habit = rng.random(), noise.random(chances.shape)
        habit /= habit.sum(axis=0)
        if before is None:
            expected["flop", (node.path,)] = share, habit
        else:
            for turn in range(49):
                expected[turn, (before, node.path)] = share, habit[:, turn]
        return share, habit

    habits = FlopSolution(*situation, keep_later=True).habits(player, ask)
    solution = FlopSolution(*situation, keep_later=True, habits=habits)
    assert len(expected) >= 100
    plain = Plain(solution, root, rounds, turn_cards, river_cards, expected)
    for path in paths:
        sums = plain.sums["flop"][path,] + 1e-12
        total = sums.sum(axis=0)
        found = solution.strategy(path)[solution._cards.combos].T
        apart = np.abs(found - sums / total)
        assert (apart @ total).max() / total.sum() < limit
    for seat in (0, 1):
        apart = solution._hand_values(seat, False) - plain.values(seat, "average")
        assert abs(apart).mean() < chips


def test_hands_that_share_a_card_never_meet():
    board = ("Ks", "Kh", "Kd")
    mine = only(("Kc4c", 1))  # it always wins, so only the size of the pot matters
    root = build_flop(500, 0, NEVER, NEVER, NEVER)
    checked = FlopSolution(board, root, [mine, only(("4c3c", 1), ("3d2h", 1))], 1, keep_later=True)
    assert checked.value(0) == pytest.approx(500, abs=1)
    # A bet that is always folded to.
    root = build_flop(500, 0, ONE_BET, NEVER, NEVER)
    locks = {(): always(1, 2), (1000,): always(0, 2)}
    folded = FlopSolution(board, root, [mine, only(("Kc4c", 1), ("3d2h", 1))], 1, locks=locks,
                          keep_later=True)
    assert folded.value(0) == pytest.approx(500, abs=1)


def test_hands_outside_the_ranges_are_played_sensibly():
    # The same known game as below. A bet with a sure winner is called half of the time.
    board = ("Ks", "Kh", "Kd")
    ranges = [only(("Kc4c", 1), ("3c2d", 1)), only(("AhAs", 1))]
    root = build_flop(1000, 0, ONE_BET, NEVER, NEVER)
    solution = FlopSolution(board, root, ranges, 300, keep_later=True)
    assert solution.strategy(())[number("Kc9d"), 1] > 0.95
    assert solution.strategy((2000,))[number("Kc9d"), 1] > 0.95
    # They also have their own places among the groups, instead of one above and one below.
    assert len(np.unique(solution._arrays["groups"][3, 20])) > 20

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


# Players with habits. The rest is tested above and with `Solution`.

def test_the_bot_makes_the_most_of_someone_who_always_calls():
    root = build_flop(1000, 0, ONE_BET, ONE_BET, NEVER)

    def calls(node, before, chances, strength):
        habit = np.zeros_like(chances)
        habit[node.moves.index(CALL_MOVE)] = 1
        return 1.0, habit

    ranges = [only(("JhJd", 1), ("4c3d", 1)), only(("AcAd", 1), ("QcTd", 1))]
    situation = FLOP, root, ranges, 200
    habits = FlopSolution(*situation, keep_later=True).habits(1, calls)
    first = FlopSolution(*situation, habits=habits).strategy(())
    assert first[number("JhJd"), 1] > 0.98 and first[number("4c3d"), 1] < 0.02


def test_no_habits_change_nothing():
    situation = FLOP, build_flop(2000, 0, ONE_BET, ONE_BET, ONE_BET), some_ranges(), 5
    plain = FlopSolution(*situation, keep_later=True)
    same = FlopSolution(*situation, habits=plain.habits(
        0, lambda node, before, chances, strength: (0.0, chances)))
    assert (plain.strategy(()) == same.strategy(())).all()


def test_habits_are_asked_for_with_each_hands_play_and_strength():
    asked = []
    solution = FlopSolution(FLOP, build_flop(1000, 0, ONE_BET, ONE_BET, ONE_BET), some_ranges(), 5,
                            keep_later=True)
    combos = solution._cards.combos

    def ask(node, before, chances, strength):
        asked.append((before, node.path))
        assert chances.shape == (len(node.moves), *strength.shape)
        assert chances.sum(axis=0) == pytest.approx(1)
        if before is None:
            assert chances == pytest.approx(solution.strategy(node.path)[combos].T, abs=1e-6)
            assert (strength == board_table(FLOP).strength[combos]).all()
        else:
            left = [card for card in DECK if card not in FLOP]
            assert strength.shape == (49, len(combos))
            assert (strength[7] == board_table((*FLOP, left[7])).strength[combos]).all()
        return 0.5, chances

    solution.habits(0, ask)
    assert (None, ()) in asked and (None, (CALL_MOVE,)) not in asked  # only the player's own
    assert ((CALL_MOVE, CALL_MOVE), ()) in asked  # the turn after two checks


def test_habits_of_another_situation_are_refused():
    root = build_flop(1000, 0, ONE_BET, NEVER, NEVER)
    with pytest.raises(ValueError, match="keep_later"):
        FlopSolution(FLOP, root, some_ranges(), 1).habits(0, None)
    habits = FlopSolution(FLOP, root, some_ranges(), 1, keep_later=True).habits(
        0, lambda node, before, chances, strength: (0.5, chances))
    for other in (build_flop(1000, 0, MANY, NEVER, NEVER),
                  build_flop(1000, 0, ONE_BET, ONE_BET, NEVER)):
        with pytest.raises(ValueError, match="another situation"):
            FlopSolution(FLOP, other, some_ranges(), 1, habits=habits)


def test_only_the_bot_gets_its_own_sizes_on_every_street():
    own = BotSizes(1, Sizes((2.0,), (), 1, all_in_until=0), BotSizes(
        1, Sizes((3.0,), (), 1, all_in_until=0), BotSizes(1, Sizes((0.1,), (), 1, all_in_until=0))))
    root = build_flop(100, 0, ONE_BET, ONE_BET, ONE_BET, bot=own)
    assert root.moves == (CALL_MOVE, 200) and root.children[0].moves == (CALL_MOVE, 400)
    turn = root.children[0].children[0].river
    assert turn.moves == (CALL_MOVE, 200) and turn.children[0].moves == (CALL_MOVE, 600)
    river = turn.children[0].children[0].river
    assert river.moves == (CALL_MOVE, 200) and river.children[0].moves == (CALL_MOVE, 100)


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

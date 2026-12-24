"""Exact scoring, checked against playing out every line at the real table with the real bot."""

import ctypes
import ctypes.util
import importlib.util
import json
import math
import shutil
import subprocess
import sys
from dataclasses import replace
from itertools import combinations, groupby, product
from random import Random
from types import SimpleNamespace

import eval7
import numpy as np
import pytest

from pokerbot import exact, trained
from pokerbot.cards import DECK, EVAL7
from pokerbot.match import play_match
from pokerbot.opponents import GtoBot
from pokerbot.table import SMALL_BLIND, Hand
from pokerbot.trained import CARD, SUIT_ORDERS, TrainedStrategy, _flops, _rename, hand_number
from test_trained import GROUPS, Trainer

pytestmark = pytest.mark.skipif(exact._library is None, reason="needs a C compiler at install")

RAINBOW, MONOTONE, PAIRED = "Ks 8d 3c", "Ks 9s 4s", "Qh Qd 7c"


def flop_number(name):
    return trained._find_board(tuple(name.split()))[0]


def write_folder(folder, seed, most_raises):
    """A made-up training folder, like the one that test_trained.py describes."""
    trainer = Trainer(most_raises)
    rng = np.random.default_rng(seed)
    (folder / trained.TREE).write_bytes(b"".join(trainer.records))
    preflop, flop, turn = (np.random.default_rng(2).integers(0, GROUPS, size, dtype=dtype)
                           for size, dtype in ((1326, "<u2"), (1755 * 1176, "<i4"),
                                               (63193 * 1128, "<u2")))
    make_symmetric(preflop, (), 0, SUIT_ORDERS)
    for name in (RAINBOW, MONOTONE, PAIRED):
        number = flop_number(name)
        board, same = _flops()[number]
        make_symmetric(flop, board, number, same)
        for card in exact.next_cards(board, same):
            longer = (*board, card.card)
            make_symmetric(turn, longer, trained._board_numbers("turn")[longer], card.same)
    for name, groups in zip(trained.GROUPS, (preflop, flop, turn)):
        groups.tofile(folder / name)
    np.save(folder / trained.RIVER_GROUPS, np.arange(2 * 990 + 1) % GROUPS)
    for (street, player), parts in trainer.sums.items():
        data = np.concatenate([rng.integers(0, 50, part.shape) * (part.sum(1, keepdims=True) > 0)
                               for part in parts], axis=None).astype("<i4")
        data.tofile(folder / trained.SUMS.format(street=street, stage=0, player=player))
    return folder


def make_symmetric(groups, board, number, same):
    """Real training gives hands the same group if only the names of suits tell them apart."""
    possible, numbers = exact.hand_numbers(board) if board else (np.full(1326, True), None)
    hands = list(zip(exact.HIGH[possible], exact.LOW[possible]))
    first = number * len(hands)
    for hand in hands:
        alike = min(hand_number([_rename(card, suits) for card in hand], board) for suits in same)
        groups[first + hand_number(hand, board)] = groups[first + alike]


@pytest.fixture(scope="module")
def strategies(tmp_path_factory):
    return [TrainedStrategy(write_folder(tmp_path_factory.mktemp(f"two-raises-{seed}"), seed, 2))
            for seed in (5, 6)]


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    """A smaller game, with only one raise on each street, to stay quick with all cards."""
    return [write_folder(tmp_path_factory.mktemp(f"one-raise-{seed}"), seed, 1)
            for seed in (5, 6)]


@pytest.fixture
def small(folders):
    return [TrainedStrategy(folder) for folder in folders]


# Cards.

def test_hand_values_put_hands_in_the_right_order():
    rng = Random(1)
    # Few suits and ranks make the rare hands common.
    decks = [DECK, [card for card in DECK if card[1] in "cd"], DECK[-24:], DECK[:20] + DECK[-4:]]
    for size in (5, 6, 7):
        found = set()
        for number in range(20_000):
            cards = rng.sample(decks[number % len(decks)], size)
            ours = exact._library.exact_hand_value(
                np.array([CARD[card] for card in cards], dtype=np.int64), size)
            found.add((eval7.evaluate([EVAL7[card] for card in cards]), ours))
        in_order = sorted(found)
        assert all(a[0] < b[0] and a[1] < b[1] for a, b in zip(in_order, in_order[1:]))
        assert {eval7.handtype(value) for value, _ in found} >= {
            "High Card", "Pair", "Two Pair", "Trips", "Straight", "Flush", "Full House", "Quads",
            "Straight Flush"}


@pytest.mark.parametrize("name", [RAINBOW, MONOTONE, PAIRED])
def test_next_cards_stand_for_every_card(name):
    board, same = _flops()[flop_number(name)]
    turns = exact.next_cards(board, same)
    assert sum(turn.weight for turn in turns) == 49
    assert {_rename(turn.card, suits) for turn in turns for suits in same} == (
        set(range(52)) - set(board))
    for turn in turns:
        rivers = exact.next_cards((*board, turn.card), turn.same)
        assert sum(river.weight for river in rivers) == 48


def test_flop_weights_add_up_to_all_flops():
    assert sum(map(exact.flop_weight, range(1755))) == math.comb(52, 3)


def test_hand_numbers_are_the_trainers():
    board = (51, 30, 7, 12)
    possible, numbers = exact.hand_numbers(board)
    hands = zip(exact.HIGH[possible], exact.LOW[possible])
    assert numbers.tolist() == [hand_number(hand, board) for hand in hands]
    assert len(numbers) == math.comb(48, 2)


# One flop. The slow way plays every line of betting at the real table.

def slow_value(worlds, me, best_from, bots):
    """What player `me` (1 for the button) wins, in chips. Each world is a hand that looks the
    same to them so far, with its weight, but where the other cards may be different."""
    if len({hand.board for hand, _ in worlds}) > 1:  # now they see which card came
        worlds = sorted(worlds, key=lambda world: world[0].board)
        return sum(slow_value(list(group), me, best_from, bots)
                   for _, group in groupby(worlds, key=lambda world: world[0].board))
    first = worlds[0][0]
    if first.finished:
        return sum(weight * hand.winnings()[me] for hand, weight in worlds)
    decisions = [bots[first.actor].decide(hand.view()) for hand, _ in worlds]
    best = first.actor == me and exact.STREETS.index(first.street) >= best_from
    values = []
    for action in dict.fromkeys(decisions[0].actions):
        after = [(hand, weight * (1 if best else decision.probability(action)))
                 for (hand, weight), decision in zip(worlds, decisions)]
        after = [(replay(hand, action), weight) for hand, weight in after if weight]
        values.append(slow_value(after, me, best_from, bots) if after else 0.0)
    return max(values) if best else sum(values)


def replay(hand, action=None):
    """A copy of a hand, after one more action. The button is always seat 1."""
    copy = Hand([*hand.holes[0], *hand.holes[1], *hand.runout], 1)
    for event in hand.history:
        if hasattr(event, "action"):
            copy.act(event.action)
    if action:
        copy.act(action)
    return copy


def actions_to(tree, start):
    """The nodes and branch numbers that lead to a start of the flop."""
    path = []
    while start:
        parent = next(i for i, row in enumerate(tree.rows)
                      if row["child"] <= start < row["child"] + row["count"])
        path.append((tree.nodes[parent], int(start - tree.rows[parent]["child"])))
        start = parent
    return path[::-1]


@pytest.mark.parametrize("name, best_from, start", [
    (RAINBOW, 4, 0), (RAINBOW, 1, 1), (MONOTONE, 4, 2), (MONOTONE, 1, 0), (MONOTONE, 2, 3),
    (PAIRED, 3, 1), (PAIRED, 1, 4),
])
@pytest.mark.parametrize("me", [0, 1])
def test_a_flop_is_worth_what_playing_it_out_gives(strategies, monkeypatch, name, best_from,
                                                   start, me):
    """With two turn cards, two river cards after each, and all cards that these stand for."""
    rng = Random(f"{name}{best_from}{me}")
    number = flop_number(name)
    board, same = _flops()[number]
    # My hand, and three that the other player may have. Hands that only differ by the names of
    # suits are as likely as each other. One is my own hand, which must not count.
    cards = rng.sample([card for card in range(52) if card not in board], 6)
    hole, *others = cards[:2], cards[2:4], cards[4:]
    weights = {frozenset(_rename(card, suits) for card in hand): weight
               for hand, weight in zip((*others, hole), (1.0, 0.25, 0.5)) for suits in same}
    taken = set(hole).union(*weights)
    every, picked = exact.next_cards, {}

    def few(cards, left_over):
        if cards not in picked:
            chosen = rng.sample([card for card in every(cards, left_over) if not taken & {
                _rename(card.card, suits) for suits in same}], 2)
            scale = {3: 45, 4: 44}[len(cards)] / sum(card.weight for card in chosen)
            picked[cards] = [replace(card, weight=card.weight * scale) for card in chosen]
        return picked[cards]

    monkeypatch.setattr(exact, "next_cards", few)
    tree = exact.Tree(strategies[0].root)
    shares = [exact.Shares(strategy, tree) for strategy in strategies]
    tables = [{1: shares[player].flop(player, number), **shares[player].late[player]}
              for player in range(2)]
    reach = np.zeros((len(tree.starts), 1326), dtype=np.float32)
    for hand, weight in weights.items():
        reach[start, hand_number(tuple(hand))] = weight
    values = exact.value_flop(tree, exact.Board(strategies[0], number), me, best_from, tables,
                              reach)

    def at_the_flop(hand):
        for node, branch in actions_to(tree, tree.starts[start]):
            hand.act(strategies[0]._real_actions(hand.view(), node)[branch])
        return hand

    worlds = []
    for hand, weight in weights.items():
        if hand & set(hole):
            continue
        for turn in few(board, same):
            changes = {_rename(turn.card, suits): suits for suits in same}
            for river in few((*board, turn.card), turn.same):
                rivers = {_rename(river.card, suits) for suits in turn.same}
                chance = turn.weight / 45 / len(changes) * river.weight / 44 / len(rivers)
                for (turn_card, suits), river_card in product(changes.items(), rivers):
                    deal = [*hand, *hole] if me else [*hole, *hand]
                    deal += [*board, turn_card, _rename(river_card, suits)]
                    worlds.append((at_the_flop(Hand([DECK[c] for c in deal], 1)), weight * chance))
    slow = slow_value(worlds, me, best_from, strategies)
    assert values[start, hand_number(hole)] * SMALL_BLIND == pytest.approx(slow, rel=1e-5, abs=0.01)
    unreached = np.delete(values, start, axis=0)
    assert not unreached.any()


@pytest.mark.parametrize("name, me, best_from", [(MONOTONE, 0, 2), (PAIRED, 1, 1)])
def test_leaving_out_cards_that_differ_by_suit_changes_nothing(small, name, me, best_from):
    """All 49 turn and 48 river cards one by one give the same for every hand."""
    number = flop_number(name)
    flop, same = _flops()[number]
    tree = exact.Tree(small[0].root)
    shares = exact.Shares(small[0], tree)
    tables = [{1: shares.flop(player, number), **shares.late[player]} for player in range(2)]
    _, reach, _ = exact.before_flop(tree, me, shares, shares)
    board = exact.Board(small[0], number)
    quick = exact.value_flop(tree, board, me, best_from, tables, reach)

    kept = board.arrays["turns"].tolist()
    turns = [card for card in range(52) if card not in flop]
    groups = []
    for card in turns:
        suits = next(suits for suits in same if _rename(card, suits) in kept)
        renamed = [hand_number([_rename(card, suits) for card in hand])
                   for hand in zip(exact.HIGH, exact.LOW)]
        groups.append(board.arrays["turn_groups"][kept.index(_rename(card, suits))][renamed])
    rivers = [river for turn in turns for river in turns if river != turn]
    board.arrays |= {
        "turns": np.array(turns), "turn_groups": np.array(groups), "rivers": np.array(rivers),
        "turn_suits": np.tile(range(4), len(turns)), "turn_suit_starts": np.arange(len(turns) + 1),
        "turn_weights": np.full(len(turns), 1 / 45), "river_weights": np.full(len(rivers), 1 / 44),
        "river_starts": np.arange(len(turns) + 1) * 48,
        "flop_suits": np.arange(4)}
    board.counts = {"flop_suit_count": 1, "turn_count": len(turns)}
    slow = exact.value_flop(tree, board, me, best_from, tables, reach)
    assert np.abs(quick - slow).max() < 1e-5 * np.abs(slow).max()


# Before the flop.

def test_play_before_the_flop_is_the_bots(strategies):
    tree = exact.Tree(strategies[0].root)
    shares = [exact.Shares(strategy, tree) for strategy in strategies]
    rng = Random(4)
    for me in range(2):
        own, reach, _ = exact.before_flop(tree, me, shares[me], shares[1 - me])
        for _ in range(20):
            cards = rng.sample(DECK, 9)
            hands = [hand_number([CARD[card] for card in cards[2 * seat:2 * seat + 2]])
                     for seat in range(2)]
            for i, start in enumerate(tree.starts):
                hand, chances = Hand(cards, 1), [1.0, 1.0]
                for node, branch in actions_to(tree, start):
                    view = hand.view()
                    action = strategies[0]._real_actions(view, node)[branch]
                    chances[view.seat] *= strategies[view.seat].decide(view).probability(action)
                    hand.act(action)
                assert own[i, hands[me]] == pytest.approx(chances[me], abs=1e-6)
                assert reach[i, hands[1 - me]] == pytest.approx(chances[1 - me], abs=1e-6)


def test_the_best_play_before_the_flop_is_the_best_of_all_plans(strategies):
    """The other player's play and what the flop is worth do not depend on the cards here, so
    every hand has the same best plan, and trying all of them finds it."""
    tree = exact.Tree(strategies[0].root)
    rng = np.random.default_rng(3)
    for me in range(2):
        mix = np.zeros((tree.widths[1 - me, 0], 1326), dtype=np.float32)
        for node in tree.choices[1 - me, 0]:
            weights = rng.dirichlet(np.ones(len(node.branches)))
            mix[node.start:node.start + len(weights)] = weights[:, None]
        theirs = SimpleNamespace(preflop=[mix, mix])
        worth = dict(zip(tree.starts, rng.normal(0, 3, len(tree.starts))))

        def value(number, plan):
            row = tree.rows[number]
            if row["kind"] == exact.FOLDED:
                return -row["amount"] if row["player"] == me else row["amount"]
            if number in worth:
                return worth[number]
            children = range(row["child"], row["child"] + row["count"])
            if row["player"] == me:
                return value(children[plan[row["slot"]]], plan)
            return sum(mix[row["slot"] + i, 0] * value(child, plan)
                       for i, child in enumerate(children))

        nodes = tree.choices[me, 0]
        plans = [dict(zip((node.start for node in nodes), plan))
                 for plan in product(*(range(len(node.branches)) for node in nodes))]
        _, reach, _ = exact.before_flop(tree, me, exact.Shares(strategies[0], tree), theirs)
        later = reach * exact.OTHER_HANDS * np.array(list(worth.values()))[:, None]
        assert exact.best_before_flop(tree, me, theirs, later) == pytest.approx(
            exact.PAIRS * max(value(0, plan) for plan in plans), rel=1e-5)


def test_suits_are_averaged_over_all_changes():
    values = np.random.default_rng(1).normal(size=(2, 1326))
    found = exact.average_all_suits(values)
    for hand in ((51, 47), (50, 5), (3, 2)):
        alike = [hand_number([_rename(card, suits) for card in hand]) for suits in SUIT_ORDERS]
        assert found[:, hand_number(hand)] == pytest.approx(values[:, alike].mean(axis=1))


# Whole strategies.

@pytest.fixture
def few_cards(monkeypatch):
    """Leave out most turn and river cards, to stay quick."""
    every = exact.next_cards

    def some(board, same):
        cards = every(board, same)
        kept = cards[::len(cards) // 3]
        scale = sum(card.weight for card in cards) / sum(card.weight for card in kept)
        return [replace(card, weight=card.weight * scale) for card in kept]

    monkeypatch.setattr(exact, "next_cards", some)


@pytest.mark.parametrize("name", [RAINBOW, MONOTONE, PAIRED])
def test_what_one_player_wins_the_other_loses(strategies, name):
    tree = exact.Tree(strategies[0].root)
    shares = [exact.Shares(strategy, tree) for strategy in strategies]
    number = flop_number(name)
    board = exact.Board(strategies[0], number, Random(1))
    tables = [{1: one.flop(player, number), **one.late[player]}
              for player, one in enumerate(shares)]
    won = []
    for me in range(2):
        own, reach, folds = exact.before_flop(tree, me, shares[me], shares[1 - me])
        values = exact.value_flop(tree, board, me, 4, tables, reach)
        won.append((folds, float((own * values).sum())))
        played = float(np.abs(own * values).sum())
    assert won[0][0] == pytest.approx(-won[1][0])
    assert won[0][1] == pytest.approx(-won[1][1], abs=1e-5 * played)
    assert abs(won[0][1]) > 1e-3 * played


def test_only_aces_go_all_in(folders):
    """On the button this folds everything but aces, which win 85.2% of the time when called."""
    strategy = TrainedStrategy(folders[0])
    aces = exact.LOW >= 48
    strategy._groups[0] = np.where(aces, 1, 2).astype(np.uint16)
    width = len(strategy.root.branches)
    sums = strategy._sums["preflop", 1] = np.array(strategy._sums["preflop", 1])
    row = strategy.root.start * GROUPS + np.arange(GROUPS)[:, None] * width + np.arange(width)
    sums[row] = 0
    sums[row[1, -1]] = sums[row[2, 1]] = 7
    score, _ = exact.versus(strategy, exact.ALWAYS_CALLS, rounds=2, workers=2)
    chance = 6 / 1326
    expected = 100 * (chance * (2 * 0.852 - 1) * 100 - (1 - chance) * 0.5)
    assert score.with_button == pytest.approx(expected, abs=0.3)


def test_the_result_agrees_with_played_hands(small):
    score, parts = exact.versus(*small, rounds=2, workers=2)
    # Each flop's two rounds differ only by luck, which the margin adds up over all flops.
    by_round = 50 * parts.mean(axis=2)
    luck = ((by_round[:, 0] - by_round[:, 1]) ** 2 / 2 / 2).sum()
    assert score.margin == pytest.approx(1.96 * math.sqrt(luck))
    played = play_match(*map(GtoBot, small), 4_000, seed=1).result
    assert abs(score.rate - played.rate) < 1.5 * (score.margin + played.margin)
    assert score.margin < played.margin / 20


def test_few_flops_give_a_wide_margin(small, few_cards):
    """By Student's t, whose table has 12.706, 3.182 and 2.201 for 1, 3 and 11 degrees."""
    assert [exact.students_t(n) for n in (1, 3, 11)] == pytest.approx([12.706, 3.182, 2.201],
                                                                      abs=1e-3)
    score, parts = exact.worst_case(small[0], "river", flops=4, workers=2)
    by_flop = 50 * parts.mean(axis=1) * 4  # each stands for a quarter of the result
    assert score.margin == pytest.approx(3.182 * by_flop.std(ddof=1) / 2, rel=1e-3)


@pytest.fixture
def known_flops(monkeypatch):
    """Skip the work on each flop, and use a made-up value for it and a hand instead."""
    def value(flop, hands):
        """Only flops of one suit are worth something, which is good for hands with a club."""
        one_suit = len({card % 4 for card in _flops()[flop][0]}) == 1
        clubs = (exact.HIGH % 4 == 0) | (exact.LOW % 4 == 0)
        return one_suit * np.where(clubs[hands], 60_000, -40_000)

    def value_flop(tree, flop, me, best_from, tables, reach):
        return np.tile(value(flop, np.arange(1326)), (len(tree.starts), 1))

    monkeypatch.setattr(exact, "Board", lambda strategy, flop: flop)
    monkeypatch.setattr(exact, "value_flop", value_flop)
    monkeypatch.setattr(exact.Shares, "flop", lambda self, player, flop: None)
    return value


def test_likely_flops_are_picked_more_often(small, known_flops):
    """One real flop in 19.3 has a single suit, but one in 6.1 of the different ones."""
    flops = 3000
    _, parts = exact.worst_case(small[0], "river", flops=flops)
    share = 4 * math.comb(13, 3) / math.comb(52, 3)
    found = (parts[:, 0] != 0).mean()
    assert found == pytest.approx(share, abs=4 * math.sqrt(share / flops))
    tree = exact.Tree(small[0].root)
    shares = exact.Shares(small[0], tree)
    for me in range(2):
        own, _, folds = exact.before_flop(tree, me, shares, shares)
        whole = known_flops(flop_number(MONOTONE), np.arange(1326)) * own
        expected = math.comb(52, 3) * whole.sum() / (1326 * 1225 * math.comb(48, 3)) / flops
        assert parts[parts[:, me] != 0, me] == pytest.approx(expected)


def test_a_perfect_opponent_from_before_the_flop_sees_every_real_flop(small, known_flops):
    reports = []
    score, parts = exact.worst_case(small[0], "preflop", report=lambda *now: reports.append(now))
    assert score.margin == 0 and reports == [(done, 1755) for done in range(1, 1756)]
    # Go through all real flops, renaming each to the one that stands for it.
    later = np.zeros(1326)
    for suit in range(4):
        for ranks in combinations(range(12, -1, -1), 3):
            flop, suits = trained._find_board(tuple(DECK[4 * rank + suit] for rank in ranks))
            renamed = [hand_number([_rename(card, suits) for card in hand])
                       for hand in zip(exact.HIGH, exact.LOW)]
            later += known_flops(flop, np.array(renamed))
    tree = exact.Tree(small[0].root)
    shares = exact.Shares(small[0], tree)
    later = np.tile(later / math.comb(48, 3), (len(tree.starts), 1))
    seats = [exact.best_before_flop(tree, me, shares, later) / (1326 * 1225) for me in range(2)]
    assert (score.without_button, score.with_button) == pytest.approx([50 * s for s in seats])
    own, _, _ = exact.before_flop(tree, 0, shares, shares)
    total = (own * later).sum() / (1326 * 1225)  # with play before the flop as it is
    assert parts[:, 0].sum() == pytest.approx(total, rel=1e-3)


def test_a_perfect_opponent_wins_more_the_earlier_it_starts(small, few_cards):
    rates = [exact.worst_case(small[0], street, flops=4, workers=2)[0].rate
             for street in ("river", "turn", "flop")]
    assert 0 < rates[0] < rates[1] < rates[2]


def test_strategies_from_different_games_are_refused(small, folders, tmp_path):
    other = shutil.copytree(folders[0], tmp_path / "other")
    groups = np.load(other / trained.RIVER_GROUPS)
    np.save(other / trained.RIVER_GROUPS, np.roll(groups, 1))
    with pytest.raises(ValueError, match="card groups"):
        exact.versus(small[0], TrainedStrategy(other))
    other = TrainedStrategy(folders[0])
    other.folder = tmp_path
    (tmp_path / trained.TREE).write_bytes(b"other bets")
    with pytest.raises(ValueError, match="different bets"):
        exact.versus(small[0], other)


def test_a_missing_river_group_is_noticed(small):
    strategy = small[0]
    strategy._river_groups = np.full(1981, -1, dtype=np.int32)
    with pytest.raises(ValueError, match="no group"):
        exact.worst_case(strategy, "river", flops=2)


def test_totals_that_are_too_large_are_noticed(small):
    strategy = small[0]
    sums = strategy._sums["turn", 0] = np.array(strategy._sums["turn", 0])
    sums[17] = -5
    with pytest.raises(ValueError, match="too large"):
        exact.worst_case(strategy, "river", flops=2)


# The command line.

def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["pokerbot.exact", *map(str, args)])
    exact.main()


def test_the_command_saves_its_results(folders, few_cards, tmp_path, monkeypatch, capsys):
    run(monkeypatch, folders[0], "--worst-case", "river", "--flops", 3, "--save", tmp_path)
    name = folders[0].name
    record = json.loads((tmp_path / f"worst-case-river-{name}-seed-1.json").read_text())
    assert f"{record['rate']:+.2f} ± {record['margin']:.2f} bb/100" in capsys.readouterr().out
    assert trained.TREE in record["strategy_sha256"]
    parts = np.array(record["small_blinds_by_flop"])
    assert parts.shape == (3, 2)
    assert 50 * parts.sum(axis=0).mean() == pytest.approx(record["rate"], abs=0.01)


def test_two_folders_can_be_compared(folders, tmp_path, monkeypatch, capsys):
    """The score itself is tested above, so this does not wait for a real one."""
    asked = []

    def versus(strategy, other, *options):
        asked.append((strategy.folder, getattr(other, "folder", other), *options))
        return exact.Score(1.5, 0.25, 2, 1), np.zeros((1755, 3, 2))

    monkeypatch.setattr(exact, "versus", versus)
    options = "--rounds", 3, "--seed", 7, "--workers", 2, "--save", tmp_path
    run(monkeypatch, folders[0], "--against", folders[1], *options)
    run(monkeypatch, folders[0], "--against", exact.ALWAYS_CALLS, *options)
    assert asked == [(folders[0], other, 3, 7, 2) for other in (folders[1], exact.ALWAYS_CALLS)]
    names = [folder.name for folder in folders]
    assert f"{names[0]} wins +1.50 ± 0.25 bb/100" in capsys.readouterr().out
    saved = tmp_path / f"exact-{names[0]}-against-{names[1]}-seed-7.json"
    assert json.loads(saved.read_text())["other_sha256"]
    assert (tmp_path / f"exact-{names[0]}-against-always-calls-seed-7.json").exists()


@pytest.mark.parametrize("args, message", [
    (["--worst-case", "turn", "--flops", 1], "at least 2"),
    (["--against", "nowhere"], "pokerbot.trained nowhere"),
    ([], "required"),
])
def test_mistakes_are_explained(folders, args, message):
    done = subprocess.run([sys.executable, "-m", "pokerbot.exact", folders[0], *map(str, args)],
                          capture_output=True, text=True)
    assert done.returncode and message in done.stderr and "Traceback" not in done.stderr


# The C part.

def test_a_c_part_with_another_layout_is_not_used(monkeypatch):
    path = importlib.util.find_spec("pokerbot._exact").origin
    assert exact.load_library(path)
    assert exact.load_library(None) is None
    assert exact.load_library(ctypes.util.find_library("c")) is None

    class Changed(ctypes.Structure):
        _fields_ = [*exact._Job._fields_, ("new", ctypes.c_int64)]

    monkeypatch.setattr(exact, "_Job", Changed)
    assert exact.load_library(path) is None


def test_too_little_memory_is_noticed(small):
    tree = exact.Tree(small[0].root)
    shares = exact.Shares(small[0], tree)
    number = flop_number(RAINBOW)
    tables = [{1: shares.flop(player, number), **shares.late[player]} for player in range(2)]
    _, reach, _ = exact.before_flop(tree, 0, shares, shares)
    board = exact.Board(small[0], number, Random(1))
    right = exact.value_flop(tree, board, 0, 1, tables, reach)
    for spots in (1, tree.spots // 3, int(tree.spots * 0.9)):
        tree.spots, before = spots, tree.spots
        with pytest.raises(RuntimeError, match="more memory"):
            exact.value_flop(tree, board, 0, 1, tables, reach)
        tree.spots = before
    assert (exact.value_flop(tree, board, 0, 1, tables, reach) == right).all()


def test_the_command_says_how_long_it_takes(monkeypatch, capsys):
    now = [0.0]
    monkeypatch.setattr(exact.time, "monotonic", lambda: now[0])
    report = exact.progress()
    for done, seconds in ((1, 18), (4, 72), (5, 90), (200, 3600), (1755, 31590)):
        now[0] = seconds
        report(done, 1755)
    assert capsys.readouterr().err.splitlines() == [
        "4 of 1,755 flops done, about 8.8 hours left",
        "200 of 1,755 flops done, about 7.8 hours left"]


def test_a_missing_c_part_is_explained(small, monkeypatch):
    monkeypatch.setattr(exact, "_library", None)
    with pytest.raises(RuntimeError, match="C compiler"):
        exact.worst_case(small[0], "river")

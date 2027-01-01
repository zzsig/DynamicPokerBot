"""Training with all hands at once, checked against a slow version that follows the same rules."""

import ctypes
import hashlib
import math
import shutil
import signal
import subprocess
import sys
from itertools import combinations, islice

import eval7
import numpy as np
import pytest

from pokerbot.game.boards import margins
from pokerbot.game.cards import DECK, EVAL7
from pokerbot.game.suits import (
    different_boards, different_flops, find_board, flop_weight, hand_number, rename,
)
from pokerbot.game.table import STREETS
from pokerbot.strategies import trained
from pokerbot.strategies.betting_tree import read_tree
from pokerbot.strategies.trained import TrainedStrategy
from pokerbot.training import board_order, board_tables, c_exact, c_trainer
from pokerbot.training.all_hands import KEPT, STATE, Training, _aligned
from pokerbot.training.board_order import FIRST_BOARDS, FIRST_FLOPS, ROUND, weight
from pokerbot.training.board_tables import ENDS, similar_flops
from pokerbot.training.c_exact import ACTS, FOLDED, SHOWDOWN
from pokerbot.training.c_trainer import (
    ALL_IN, BINS, ENDED, FLOP_HANDS, FOLDS, GOES_ON, HANDS, LANES, MOST_ACTIONS, NEXT_STREET, SHOWS,
    c_functions,
)
from pokerbot.training.exact import worst_case
from pokerbot.training.exact_flop import HIGH, LOW
from pokerbot.training.layout import Layout, nodes_of
from pokerbot.training.tree import Tree

from test_exact import (  # noqa: F401
    MONOTONE, PAIRED, RAINBOW, few_cards, flop_number, make_symmetric,
)
from test_trained import Trainer

pytestmark = pytest.mark.skipif(c_trainer._library is None or c_exact._library is None,
                                reason="needs a C compiler at install")

FLOP_GROUPS = 40  # on each flop


def write_folder(folder, trainer=None):
    """What slumbot2019 prepares, with made-up card groups and nothing trained. Working out where
    every hand ends takes too long here, so this is made up as well."""
    folder.mkdir()
    (folder / trained.TREE).write_bytes(b"".join((trainer or Trainer(1)).records))
    np.save(folder / trained.RIVER_GROUPS, np.arange(1981) % 12)
    rng = np.random.default_rng(3)
    turns = rng.integers(0, 50, 63193 * 1128, dtype="<u2")
    turns[:50] = np.arange(50)  # each group is there
    turns.tofile(folder / trained.GROUPS[2])
    suited = HIGH % 4 == LOW % 4
    high, low = HIGH // 4, LOW // 4
    classes = np.where(suited, low * 13 + high, high * 13 + low)
    classes.astype("<u2").tofile(folder / trained.GROUPS[0])
    flops = rng.integers(0, FLOP_GROUPS, (1755, FLOP_HANDS), dtype="<i4")
    flops[:, :FLOP_GROUPS] = np.arange(FLOP_GROUPS)
    flops += FLOP_GROUPS * np.arange(1755, dtype="<i4")[:, None]
    flops.tofile(folder / trained.GROUPS[1])
    ends = rng.multinomial(HANDS, rng.dirichlet(np.ones(BINS), (1755, FLOP_HANDS)))
    np.save(folder / ENDS, ends.astype(np.uint16))
    return folder


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return write_folder(tmp_path_factory.mktemp("game") / "game")


@pytest.fixture
def copy(folder, tmp_path):
    """The same for a test that changes something."""
    return shutil.copytree(folder, tmp_path / "game")


def run(training, boards, weights=None, luck=None):
    """Train on these boards with one thread. Returns what each player won."""
    boards = np.array(boards, dtype=np.int32)
    weights = np.ones((len(boards), 4)) if weights is None else weights
    weights = np.ascontiguousarray(weights, dtype=np.float32)
    won, done = np.zeros(2), ctypes.c_int64(0)
    space = training._space[0].ctypes.data
    luck = training.luck[0] if luck is None else luck
    c_functions().all_hands_run(ctypes.byref(training.job), boards, weights, len(boards),
                                     ctypes.byref(done), luck.ctypes.data, space + -space % 64, won)
    return won


# The layout of the betting tree.

def sizes_that_differ(level):
    """Odd bets, so that situations have different numbers of actions and don't all fit together."""
    return {level + 2, 200} if level % 3 else {2 * level, 3 * level, 200}


@pytest.mark.parametrize("trainer", [Trainer(1), Trainer(2, sizes_that_differ)])
def test_every_action_has_one_place_and_leads_where_it_should(trainer):
    root, _ = read_tree(b"".join(trainer.records))
    layout = Layout(nodes_of(Tree(root)))
    nodes = layout.nodes
    seen = {0}  # situations with a choice
    waiting = []  # (street, batch, lane, node) at the start of the flop

    for place, row in enumerate(layout.early):
        node = nodes[layout.early_nodes[place]]
        if row["count"]:
            assert (row["player"], row["count"]) == (node["player"], node["count"])
            children = layout.early_nodes[row["child"]:row["child"] + row["count"]]
            assert children == list(range(node["child"], node["child"] + node["count"]))
        else:
            waiting.append((0, *divmod(int(row["place"]), LANES), layout.early_nodes[place]))
    assert sorted(row["first"] for row in layout.early if row["count"]) == [
        sum(layout.early["count"][:i]) for i, row in enumerate(layout.early) if row["count"]]

    def visit(street, spot, lane, node):
        """Follow one lane through a street."""
        tables, row = layout.streets[street], nodes[node]
        assert node not in seen and row["kind"] == ACTS and row["street"] == street + 1
        seen.add(node)
        spot = tables["spots"][spot]
        assert spot["player"] == row["player"]
        for action in range(spot["count"]):
            number = spot["act"] + action
            act, lanes = tables["acts"][number], layout.lanes[street][number]
            assert len(lanes) == act["width"]
            if action >= row["count"]:
                assert lane >= act["width"] and act["even"][lane] == act["amount"][lane] == 0
                continue
            assert lanes[lane] == (node, action)
            assert act["even"][lane] == pytest.approx(1 / row["count"])
            child = int(row["child"]) + action
            after = nodes[child]
            if act["kinds"] == GOES_ON:
                assert after["street"] == street + 1 and act["amount"][lane] == 0
                visit(street, act["child"], lane, child)
            elif after["kind"] == FOLDED or after["kind"] == SHOWDOWN and street:
                assert act["kinds"] & (FOLDS if after["kind"] == FOLDED else SHOWS)
                assert act["amount"][lane] == after["amount"]
            else:
                assert act["kinds"] & NEXT_STREET
                found = []
                for link in tables["act_links"][act["child"]:act["child"] + act["links"]]:
                    link = layout.streets[street + 1]["links"][link]
                    assert link["act"] == number
                    if link["to_mask"][lane]:
                        to = link["to"][lane]
                        assert link["mask"][to] and link["from"][to] == lane
                        found.append((street + 1, link["batch"], to, child))
                waiting.extend(found)
                assert len(found) == 1

    for street, batch, lane, node in waiting:  # grows on the way
        batch, row = layout.streets[street]["batches"][batch], nodes[node]
        if row["kind"] == ACTS:
            visit(street, batch["root"], lane, node)
            continue
        assert batch["root"] == (ENDED if row["kind"] == FOLDED else ALL_IN)
        wins = [row["amount"]] * 2
        if row["kind"] == FOLDED:
            wins[row["player"]] *= -1
        assert batch["amounts"][:, lane].tolist() == wins

    # Everything has been seen. Situations without a choice have become what follows them.
    def key(node):
        return tuple(nodes[node][name].item() for name in ("street", "player", "slot"))

    later = {key(i) for i in range(len(nodes)) if nodes[i]["street"] and nodes[i]["kind"] == ACTS}
    assert {key(node) for node in seen if node} == later and len(seen) == len(later) + 1
    assert len(later) == sum(len(lanes[spot["act"]]) for lanes, tables in zip(
        layout.lanes, layout.streets) for spot in tables["spots"])
    for tables in layout.streets:
        acts = tables["acts"][np.argsort(tables["acts"]["first"])]
        assert (acts["first"] == np.cumsum([0, *acts["width"][:-1]])).all()


def test_trees_with_too_many_actions_are_refused():
    """Fold, call and up to six raises are fine."""
    def nodes_with(raises):
        trainer = Trainer(1, lambda level: set(range(4, 4 + raises)) if level == 2 else {200})
        return nodes_of(Tree(read_tree(b"".join(trainer.records))[0]))

    assert nodes_with(6)["count"].max() == MOST_ACTIONS
    with pytest.raises(ValueError, match="9 actions"):
        nodes_with(7)


# The rules.

class SlowTraining:
    """The same rules for one board at a time, with a table of which hands can meet and who wins."""

    def __init__(self, training):
        self.job, self.nodes = training.job, training.layout.nodes
        self.arrays, self.groups = training._arrays, training.groups
        self.strategy = TrainedStrategy(training.folder)
        self.regrets, self.played, self.luck = {}, {}, {}

    def learn(self, flop, turn, river, learner, weights):
        self.flop, self.learner, self.weights = flop, learner, weights
        cards = [*different_flops()[flop][0], turn, river]
        names = [DECK[card] for card in cards]
        on = [np.isin(HIGH, cards[:size]) | np.isin(LOW, cards[:size]) for size in (0, 3, 5)]
        self.there = [~off for off in on]  # hands that avoid nothing, the flop and all five cards
        self.meets = ((HIGH[:, None] != HIGH) & (HIGH[:, None] != LOW)
                      & (LOW[:, None] != HIGH) & (LOW[:, None] != LOW))
        ends = margins(tuple(sorted(names)))
        strength = np.array([ends.get((high, low), 0) for high, low in zip(HIGH, LOW)])
        self.margin = strength
        value = np.array([self.rank(names, high, low) for high, low in zip(HIGH, LOW)])
        alive = self.there[2]
        self.beats = self.meets * alive[:, None] * alive * np.sign(value[:, None] - value)
        hands = [(DECK[high], DECK[low]) for high, low in zip(HIGH, LOW)]
        self.group = [np.array([self.strategy.card_group(hand, names[:size]).number if ok else 0
                                for hand, ok in zip(hands, alive)]) for size in (0, 3, 4, 5)]
        places = np.zeros(1326, dtype=int)
        places[self.there[1]] = np.arange(FLOP_HANDS)  # their order among the hands of the flop
        steps = self.arrays["flop_steps"][flop][places]
        ends = self.arrays["ends"][flop][places] / HANDS
        classes = self.arrays["preflop_groups"]
        self.steps = [(steps, self.arrays["flop_chances"][classes]),
                      ((strength + 990) * BINS // 1981, ends)]
        ones = np.ones(1326)
        won = self.value(0, 0, [ones, ones], [ones, ones])
        return float(won[learner][alive].sum())

    @staticmethod
    def rank(names, high, low):
        if DECK[high] in names or DECK[low] in names:
            return 0
        return eval7.evaluate([EVAL7[name] for name in (*names, DECK[high], DECK[low])])

    def value(self, number, street, reach, part):
        """What each player wins with each hand, against all hands of the other one. `part` is how
        much each hand counts in what its group learns."""
        node = self.nodes[number]
        alive = self.there[2]
        if node["kind"] == FOLDED:
            won = [node["amount"] * alive * (self.meets @ (reach[1 - me] * alive))
                   for me in range(2)]
            won[node["player"]] *= -1
            return won
        if node["kind"] == SHOWDOWN:
            won = [node["amount"] * (self.beats @ reach[1 - me]) for me in range(2)]
            return self.without_luck(number, street, reach, won)
        if node["street"] != street:
            street = int(node["street"])
            if street > 1:  # hands of one group can have different pasts now
                least = self.job.least
                part = [least + (1 - least) * r * alive / max((r * alive).max(), 1e-30)
                        for r in reach]
            return self.without_luck(number, street - 1, reach,
                                     self.value(number, street, reach, part))
        me, count = int(node["player"]), int(node["count"])
        groups, key = self.group[street], (street, me, int(node["slot"]))
        regrets = self.regrets.setdefault(key, np.zeros((self.groups[street], count)))
        played = self.played.setdefault(key, np.zeros((self.groups[street], count)))
        above = np.maximum(regrets, 0)
        total = above.sum(axis=1, keepdims=True)
        shares = np.divide(above, total, out=np.full_like(regrets, 1 / count), where=total > 0)
        if street == 0:
            groups = self.arrays["preflop_groups"]  # also for the hands that the board rules out
        elif street == 1:
            groups = np.where(alive, groups, self.other_groups())
        shares = shares[groups]
        won, values = [np.zeros(1326), np.zeros(1326)], []
        for action in range(count):
            after = list(reach)
            after[me] = reach[me] * shares[:, action]
            result = self.value(int(node["child"]) + action, street, after, part)
            values.append(result[me])
            won[me] += shares[:, action] * result[me]
            won[1 - me] += result[1 - me]
        for action in range(count if me == self.learner else 0):
            better = (values[action] - won[me]) * part[me]
            regrets[:, action] += np.bincount(groups[alive], better[alive], len(regrets))
            played[:, action] += self.weights[street] * np.bincount(
                groups[alive], (reach[me] * shares[:, action])[alive], len(regrets))
        if me == self.learner:  # on the flop, also groups that this turn and river rule out fade
            learned = np.unique(groups[self.there[1] if street == 1 else alive])
            regrets[learned] *= np.where(regrets[learned] < 0, self.job.below, 1)
        return won

    def other_groups(self):
        """The groups of all hands on the flop, also of those that later cards rule out."""
        groups = np.zeros(1326, dtype=int)
        groups[self.there[1]] = self.arrays["flop_groups"][FLOP_HANDS * self.flop:][:FLOP_HANDS]
        return groups

    def without_luck(self, number, street, reach, won):
        if street > 1:
            return won
        alive, (steps, chances) = self.there[2], self.steps[street]
        result = []
        for me in range(2):
            values, weights = self.luck.setdefault((number, me), (np.zeros(BINS), np.zeros(BINS)))
            usual = np.divide(values, weights, out=np.zeros(BINS), where=weights > 1e-6)
            met = self.meets @ (reach[1 - me] * self.there[street])
            result.append(alive * (won[me] - met * (usual[steps] - chances @ usual)))
            if me != self.learner:
                continue
            values *= self.job.fade
            weights *= self.job.fade
            values += np.bincount(steps[alive], (won[me] * met)[alive], BINS)
            weights += np.bincount(steps[alive], (met * met)[alive], BINS)
        return result


def test_training_follows_the_rules(tmp_path):
    folder = write_folder(tmp_path / "game", Trainer(1, lambda level: {3 * level, 200}))
    flops, turns = (np.fromfile(folder / name, dtype)
                    for name, dtype in zip(trained.GROUPS[1:], ("<i4", "<u2")))
    boards = []
    for name, turn, river, learner in ((MONOTONE, 40, 3, 0), (RAINBOW, 11, 30, 1),
                                       (PAIRED, 48, 2, 0), (MONOTONE, 7, 41, 1),
                                       (MONOTONE, 45, 12, 0)):
        number = flop_number(name)
        flop, same = different_flops()[number]
        deck = [card for card in range(52) if card not in flop]
        boards.append((number, deck[turn], deck[river], learner))
        # Hands that differ only by the names of suits have the same groups in real training.
        make_symmetric(flops, flop, number, same)
        there = find_board(tuple(DECK[card] for card in (*flop, deck[turn])))[0]
        board = next(islice(different_boards("turn"), there, None))
        make_symmetric(turns, board, there, [
            suits for suits in same if rename(board[3], suits) == board[3]])
        assert board[:3] == flop
    # The first group of the last flop gets a single hand, with that board's turn card.
    here = flops[FLOP_HANDS * number:][:FLOP_HANDS]
    here[here == here.min()] += 1
    alone = tuple(sorted((boards[-1][1], DECK.index("Jc")), reverse=True))
    here[hand_number(alone, flop)] = here.min() - 1
    flops.tofile(folder / trained.GROUPS[1])
    turns.tofile(folder / trained.GROUPS[2])

    training = Training(folder)
    training.save()  # the slow version looks up the card groups in it
    slow = SlowTraining(training)
    rng = np.random.default_rng(5)
    for board in boards:
        weights = rng.uniform(0.5, 2, 4)
        won = np.zeros(2)
        won[board[3]] = slow.learn(*board, np.float32(weights))
        assert run(training, [board], weights[None]) == pytest.approx(won, rel=2e-4)
    for street in range(4):
        for player in range(2):
            for name in ("regrets", "played"):
                rows = dict(training._rows(getattr(training, name)[street], street, player))
                expected = {first: table for (s, p, first), table in getattr(slow, name).items()
                            if (s, p) == (street, player)}
                assert rows.keys() == expected.keys()
                largest = max(table.max() for table in expected.values())
                assert largest > 0
                for first, table in expected.items():
                    assert rows[first] == pytest.approx(table, abs=2e-4 * largest)


# Luck.

def ends_of(number):
    """The real table for one flop."""
    ends = np.zeros((FLOP_HANDS, BINS), dtype=np.uint16)
    flop = np.array(different_flops()[number][0], dtype=np.uint8)
    c_functions().all_hands_ends(flop, ends.ctypes.data)
    return ends


def test_the_ends_of_a_hand_are_counted_right():
    """One hand by hand, over all turns and rivers."""
    number = flop_number(PAIRED)
    flop = [DECK[card] for card in different_flops()[number][0]]
    ends = ends_of(number)
    assert (ends.sum(axis=1) == HANDS).all()
    hand = [name for name in ("Jh", "Js", "Jc", "Jd") if name not in flop][:2]
    deck = [name for name in DECK if name not in flop + hand]
    expected = np.zeros(BINS, dtype=int)
    for turn, river in combinations(deck, 2):
        board = [EVAL7[name] for name in (*flop, turn, river)]
        mine = eval7.evaluate([*board, *(EVAL7[name] for name in hand)])
        margin = 0
        left = [EVAL7[name] for name in deck if name not in (turn, river)]
        for theirs in combinations(left, 2):
            value = eval7.evaluate([*board, *theirs])
            margin += (mine > value) - (mine < value)
        expected[(margin + 990) * BINS // 1981] += 1
    place = hand_number([DECK.index(name) for name in hand], different_flops()[number][0])
    assert ends[place].tolist() == expected.tolist()


def test_the_folder_keeps_the_ends(tmp_path, monkeypatch):
    some = different_flops()[:2]
    monkeypatch.setattr(board_tables, "different_flops", lambda: some)
    ends = board_tables.flop_ends(tmp_path)
    assert (ends == [ends_of(0), ends_of(1)]).all()
    monkeypatch.setattr(c_trainer, "_library", None)
    assert (board_tables.flop_ends(tmp_path) == ends).all()
    assert [path.name for path in tmp_path.iterdir()] == [ENDS]


def test_steps_on_the_flop_are_equally_common(folder):
    training = Training(folder)
    steps, chances = (training._arrays[name] for name in ("flop_steps", "flop_chances"))
    assert np.bincount(steps.ravel()) == pytest.approx(1755 * FLOP_HANDS / BINS, rel=0.01)
    average = training._arrays["ends"] @ np.arange(BINS)
    for step in range(BINS - 1):
        assert average[steps == step].max() <= average[steps == step + 1].min()
    # One class of hands by hand.
    ace_king = [(high, low) for high, low in zip(HIGH, LOW)
                if high // 4 == 12 and low // 4 == 11 and high % 4 == low % 4]
    count = np.zeros(BINS)
    for number, (flop, _) in enumerate(different_flops()):
        for hand in ace_king:
            if not set(hand) & set(flop):
                count[steps[number, hand_number(hand, flop)]] += flop_weight(number)
    group = training._arrays["preflop_groups"][hand_number(ace_king[0])]
    assert chances[group] == pytest.approx(count / count.sum())


def test_taking_out_luck_changes_nothing_on_average(tmp_path):
    """Whatever was learned about luck, over all turns and rivers of a flop the average stays."""
    folder = write_folder(tmp_path / "game", Trainer(1, lambda level: {3 * level, 200}))
    number = flop_number(PAIRED)
    ends = np.load(folder / ENDS)
    ends[number] = ends_of(number)
    np.save(folder / ENDS, ends)
    training = Training(folder)
    rng = np.random.default_rng(8)
    for table in training.regrets:
        # So large that these boards change nothing in them.
        table[:] = rng.exponential(1e20, 1 << 16)[np.arange(len(table)) % 65_521]
    left = [card for card in range(52) if card not in different_flops()[number][0]]
    boards = [(number, turn, river, 0) for turn, river in combinations(left, 2)]
    won = []
    for size in (0, 1e4):
        # The same here.
        luck = np.full_like(training.luck[0], 1e25)
        flop = 2 * training.job.street[1].batch_count
        luck[:, 0] *= size * rng.normal(size=luck[:, 0].shape)
        luck[:flop, 0] = 0  # before the flop, only the average over all flops stays
        training.job.fade = 1
        won.append([run(training, [board], luck=_aligned(luck))[0] for board in boards])
    without, with_luck = np.array(won)
    changes = with_luck - without
    assert changes.std() > without.std() / 10
    assert abs(changes.mean()) < changes.std() / 1000


# Boards.

def test_boards_are_drawn_evenly(folder):
    training = Training(folder)
    first, their_visits = training.order.draw(0, FIRST_BOARDS)
    assert set(first[:FIRST_FLOPS, 0]) == set(training.order.first_flops)
    assert len(set(training.order.first_flops)) == FIRST_FLOPS
    assert np.bincount(first[:98 * FIRST_FLOPS, 0]).max() == their_visits.max()
    boards, visits = training.order.draw(FIRST_BOARDS, 13 * ROUND)
    flops = np.array([flop for flop, _ in different_flops()])[boards[:, 0]]
    cards = np.sort(np.concatenate([flops, boards[:, 1:3]], axis=1))
    assert (cards[:, 1:] > cards[:, :-1]).all()  # five different ones
    weights = [flop_weight(number) for number in range(1755)]
    for start in range(0, len(boards), ROUND):
        assert np.bincount(boards[start:start + ROUND, 0]).tolist() == weights
    for number in (0, 700, 1754):
        here = boards[boards[:, 0] == number]
        assert visits[boards[:, 0] == number].tolist() == list(range(1, len(here) + 1))
        for start in range(0, len(here) - 48, 49):
            assert len(set(here[start:start + 49, 1])) == 49  # each turn card once
        assert (here[1:, 3] == 1 - here[:-1, 3]).all()  # the players learn in turns
    expected = np.zeros(52)
    for times, (flop, _) in zip(weights, different_flops()):
        expected[[card for card in range(52) if card not in flop]] += 13 * times / 49
    for place in (1, 2):
        assert np.bincount(boards[:, place]) == pytest.approx(expected, rel=0.06)
    middle, their_visits = training.order.draw(FIRST_BOARDS + ROUND - 5, ROUND + 9)
    assert (middle == boards[ROUND - 5:2 * ROUND + 4]).all()
    assert (their_visits == visits[ROUND - 5:2 * ROUND + 4]).all()
    middle, their_visits = training.order.draw(FIRST_BOARDS - 300, 500)
    assert (middle == np.concatenate([first[-300:], boards[:200]])).all()
    assert their_visits[-200:].tolist() == visits[:200].tolist()
    training.order.seed = 2
    assert (training.order.draw(0, 100)[0] != first[:100]).any()


def test_each_flop_is_like_a_similar_one(folder):
    first = Training(folder).order.first_flops
    similar = similar_flops(first)
    assert (similar[first] == first).all() and set(similar) == set(first)
    flops = np.array([flop for flop, _ in different_flops()])

    def shape(number):
        return len(set(flops[number] % 4)), len(set(flops[number] // 4))

    shapes = {shape(number) for number in first}
    for number, other in enumerate(similar):
        assert shape(number) == shape(other) or shape(number) not in shapes
    apart = np.abs(flops.max(axis=1) - flops[similar].max(axis=1)) // 4
    assert apart.mean() < 1


def test_the_other_flops_begin_when_the_first_boards_are_done(folder, monkeypatch):
    monkeypatch.setattr(board_order, "FIRST_BOARDS", 4)
    training = Training(folder)
    drawn = training.order.draw(0, 5)[0][:, 0]
    similar = similar_flops(training.order.first_flops)
    others = np.setdiff1d(np.flatnonzero(np.isin(similar, drawn[:4])), drawn)
    assert len(others) > 10
    groups = np.fromfile(folder / trained.GROUPS[1], dtype="<i4").reshape(1755, FLOP_HANDS)

    def learned():
        """How much each of these flops has, summed over the players."""
        regrets = sum(table.sum(axis=1) for table in tables_of_flops(training)[:2])
        return regrets[groups[others]].max(axis=1)

    training.run(3)
    assert not learned().any()
    training.run(2)
    assert learned().all()


def test_other_flops_begin_with_what_a_similar_one_learned(folder):
    training = Training(folder, workers=2)
    training.run(2 * FIRST_FLOPS)
    before = tables_of_flops(training)
    training.copy_flops()
    # Averages count by the third power, and the first n of those add up to (n * (n + 1) / 2) ** 2.
    visits = math.ceil(FIRST_BOARDS / FIRST_FLOPS)
    kept = (KEPT * (KEPT + 1) / (visits * (visits + 1))) ** 2
    after = tables_of_flops(training)
    similar = similar_flops(training.order.first_flops)
    groups = np.fromfile(folder / trained.GROUPS[1], dtype="<i4").reshape(1755, FLOP_HANDS)
    ends = np.cumsum(np.load(folder / ENDS).astype(int), axis=2)
    learned = 0
    for flop in [*range(0, 1755, 97), *training.order.first_flops[:3]]:
        other = similar[flop]
        apart = np.abs(ends[flop][:FLOP_GROUPS, None] - ends[other]).sum(axis=2)
        rows = groups[other][apart.argmin(axis=1)]  # the first hands have a group each
        if other == flop:
            rows = groups[flop][:FLOP_GROUPS]
        for old, new, share in zip(before, after, (1, 1, kept, kept)):
            assert new[groups[flop][:FLOP_GROUPS]] == pytest.approx(share * old[rows])
            learned += (new[groups[flop]] > 0).sum()
    assert learned


def test_each_flop_soon_plays_what_it_learned_itself(folder):
    """After 100 thousand boards, that counts more in its averages than what it began with."""
    boards, visits = Training(folder).order.draw(FIRST_BOARDS, 100_000 - FIRST_BOARDS)
    itself = np.bincount(boards[:, 0], weight(visits), 1755)
    assert itself.min() > weight(np.arange(1, KEPT + 1)).sum()


# Whole folders.

def tables_of_flops(training):
    """The regrets of each player and then their averages, by group and action."""
    return [np.concatenate([rows for _, rows in training._rows(table, 1, player)], axis=1)
            for table in (training.regrets[1], training.played[1]) for player in range(2)]


def tables_of(training):
    return [table.copy() for table in training.regrets + training.played]


def test_training_goes_on_where_it_stopped(copy, monkeypatch):
    monkeypatch.setattr(board_order, "FIRST_BOARDS", 14)
    through, first = Training(copy), Training(copy)
    through.run(24)
    first.run(10)
    first.save()
    assert not list(copy.glob("*.part"))
    assert first.luck[0].any()
    for luck in Training(copy, workers=2).luck:
        assert (luck == first.luck[0]).all()
    second = Training(copy)
    assert (second.stage, second.boards) == (0, 10)
    second.run(14)
    for expected, table in zip(tables_of(through), tables_of(second)):
        assert expected.any() and (table == expected).all()
    second.save()
    assert trained.latest_stage(copy) == second.stage == 1


def test_later_boards_count_more(folder):
    """The first situation sees every hand on every board, and threads share the boards."""
    training = Training(folder, workers=2)
    training.run(300)
    training.run(100)
    first = training._rows(training.played[0], 0, 1)
    learners = training.order.draw(0, 400)[0][:, 3]
    assert sum(rows.sum() for number, rows in first if number == 0) == pytest.approx(
        HANDS * learners @ (np.arange(1, 401) / 1000) ** 3, rel=0.02)  # threads lose a little


def test_how_much_each_board_counts(folder):
    """In the averages: on the flop by the visits so far, and elsewhere by all boards so far."""
    start, count = 3 * FIRST_FLOPS - 3, 6
    training, expected = Training(folder), Training(folder)
    training.boards = start
    training.run(count)
    numbers = np.arange(start + 1, start + count + 1) / 1000
    weights = np.stack([numbers, [3, 3, 3, 4, 4, 4], numbers, numbers], axis=1) ** 3
    run(expected, expected.order.draw(start, count)[0], weights)
    for table, other in zip(tables_of(training), tables_of(expected)):
        assert table.any() and (table == other).all()


def test_the_bot_plays_what_was_trained(copy):
    training = Training(copy)
    training.run(20)
    training.save()
    _, widths = read_tree((copy / trained.TREE).read_bytes())
    for street, name in enumerate(STREETS):
        for player in range(2):
            path = copy / trained.SUMS.format(street=street, stage=0, player=player)
            groups = training.groups[street]
            totals = np.fromfile(path, dtype="<i4")
            assert len(totals) == widths[name, player] * groups
            for first, rows in training._rows(training.played[street], street, player):
                saved = totals[first * groups:][:rows.size].reshape(rows.shape)
                most = rows.max(axis=1, keepdims=True)
                assert saved == pytest.approx(1e6 * rows / np.where(most > 0, most, 1), abs=1)
    TrainedStrategy(copy)


def test_training_makes_a_strategy_stronger(few_cards, copy):  # noqa: F811
    """Only on the river, where the groups here are by strength."""
    np.save(copy / trained.RIVER_GROUPS, np.arange(1981) * 12 // 1981)
    # Threads that share boards get in each other's way by chance, more so on a busy computer. So with
    # two of them how strong this short training gets is not certain.
    training = Training(copy)
    rates = []
    for boards in (1, 1000):
        training.run(boards)
        training.save()
        rates.append(worst_case(TrainedStrategy(copy), "river", flops=3)[0].rate)
    assert rates[1] < rates[0] / 3


def test_a_failed_save_leaves_no_half_stage(copy, monkeypatch):
    training = Training(copy)
    training.run(2)
    training.save()
    before = {path.name: path.stat().st_mtime_ns for path in copy.iterdir()}

    def full(numbers):
        raise OSError("No space left on device")

    monkeypatch.setattr(training, "_state", full)
    with pytest.raises(OSError, match="No space"):
        training.save()
    after = {path.name: path.stat().st_mtime_ns for path in copy.iterdir()}
    assert {name: time for name, time in after.items() if not name.endswith(".part")} == before
    assert len(after) > len(before) and training.stage == 0


def test_wrong_files_are_refused(copy):
    Training(copy).save()
    state = copy / STATE
    state.write_bytes(state.read_bytes()[1:])
    with pytest.raises(ValueError, match="does not match"):
        Training(copy)
    state.unlink()
    with pytest.raises(ValueError, match="another way"):
        Training(copy)
    flops = np.fromfile(copy / trained.GROUPS[1], dtype="<i4")
    (flops % FLOP_GROUPS).tofile(copy / trained.GROUPS[1])
    with pytest.raises(ValueError, match="no other flop"):
        Training(copy)
    np.save(copy / trained.RIVER_GROUPS, np.where(np.arange(1981) == 990, -1, 0)[:-31])
    with pytest.raises(ValueError, match="no group"):
        Training(copy)


def test_river_groups_have_the_numbers_that_slumbot2019_gives_them(tmp_path):
    """Otherwise strategies for different stack sizes could not share their card groups."""
    groups = board_tables.river_groups(tmp_path)
    saved = np.load(tmp_path / trained.RIVER_GROUPS)
    # The list that was once made from slumbot2019's own file of 5.5 GB.
    assert hashlib.sha256(saved.astype("<i4").tobytes()).hexdigest() == (
        "f3a166e1dbb43eec2ed8699fbb597bde404f73452a1a3c6feeffb79a4c8e46a5")
    assert (saved >= 0).sum() == board_tables.RIVER_MARGINS == saved.max() + 1
    assert (groups == np.maximum(saved, 0)).all()

    # The same by hand for the first few boards.
    first = {}
    for board in islice(different_boards("river"), 20):
        found = margins(tuple(sorted(DECK[card] for card in board)))
        for hand in sorted(found, key=lambda hand: hand_number(hand, board)):
            first.setdefault(found[hand], len(first))
    assert len(first) > 30
    assert {margin: saved[margin + 990] for margin in first} == first


# The command line.

def command(*args):
    return [sys.executable, "-m", "pokerbot.all_hands", *map(str, args)]


def test_the_command_trains_and_saves(copy):
    done = subprocess.run(command(copy, "--boards", 0.02, "--stages", 2, "--workers", 2),
                          capture_output=True, text=True)
    assert "Stage 0: 20 boards in all" in done.stdout, done.stderr
    assert "Stage 1: 40 boards in all, 20 of them now" in done.stdout
    assert trained.latest_stage(copy) == 1
    TrainedStrategy(copy)


def test_ctrl_c_stops_at_once_and_saves_nothing(copy):
    process = subprocess.Popen(command(copy, "--boards", 1000, "--workers", 2),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               # A shell's background jobs ignore Ctrl-C, and pass that on.
                               preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    assert "GB of memory" in process.stdout.readline()
    process.send_signal(signal.SIGINT)
    try:
        _, message = process.communicate(timeout=20)
    finally:
        process.kill()
    assert message.startswith("Stopped.") and process.returncode
    assert not list(copy.glob("sumprobs*"))


def test_random_numbers_are_loaded_before_training_starts():
    """NumPy usually loads them on first use, and a Ctrl-C in that moment is lost."""
    code = "import sys, pokerbot.all_hands; sys.exit('numpy.random' not in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


@pytest.mark.parametrize("args, message", [
    (["--boards", 0], "above zero"), (["--workers", 0], "above zero"), ([], "betting_tree"),
])
def test_mistakes_are_explained(tmp_path, args, message):
    done = subprocess.run(command(tmp_path, *args), capture_output=True, text=True)
    assert done.returncode and message in done.stderr and "Traceback" not in done.stderr

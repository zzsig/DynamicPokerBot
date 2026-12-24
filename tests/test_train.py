"""The training loop, checked against a slow version that follows the same rules."""

import ctypes
import hashlib
import signal
import subprocess
import sys
from itertools import islice
from random import Random

import eval7
import numpy as np
import pytest

from pokerbot import exact, train, trained
from pokerbot.cards import DECK, EVAL7
from pokerbot.table import STREETS
from pokerbot.trained import TrainedStrategy, _board_numbers, _flops
from pokerbot.train import Training
from test_exact import few_cards, make_symmetric  # noqa: F401
from test_trained import GROUPS, Trainer

pytestmark = pytest.mark.skipif(train._library is None or exact._library is None,
                                reason="needs a C compiler at install")

SHAPES = (1326, "<u2"), (1755 * 1176, "<i4"), (63193 * 1128, "<u2")


def write_folder(folder, trainer, groups=(GROUPS,) * 3, river=GROUPS):
    """What slumbot2019 prepares, with random card groups and nothing trained."""
    folder.mkdir(exist_ok=True)
    (folder / trained.TREE).write_bytes(b"".join(trainer.records))
    rng = np.random.default_rng(2)
    for name, count, (size, dtype) in zip(trained.GROUPS, groups, SHAPES):
        table = rng.integers(0, count, size, dtype=dtype)
        table[:count] = np.arange(count)  # each group is there
        table.tofile(folder / name)
    if river:
        np.save(folder / trained.RIVER_GROUPS, np.arange(1981) % river)
    return folder


def deals_of(seed, count):
    cards = np.empty(9 * count, dtype=np.uint8)
    train._library.train_cards(seed, count, cards)
    return cards.reshape(count, 9)


def look_up(training, cards):
    """The groups by player and street, and 1 if player 0 wins, -1 if the button does."""
    groups = np.empty((2, 4), dtype=np.int32)
    winner = train._library.train_look_up(ctypes.byref(training.job), cards, groups.reshape(-1))
    return groups.tolist(), winner


# Cards.

def test_hands_get_the_groups_that_the_bot_uses(tmp_path):
    folder = write_folder(tmp_path, Trainer(1), (169, 5000, 5000), river=0)
    deals = deals_of(3, 150)
    turns = list(_board_numbers("turn"))
    tables = [np.fromfile(folder / name, dtype) for name, (_, dtype) in zip(trained.GROUPS, SHAPES)]
    # Real groups do not depend on the names of suits, so make the boards here like that too.
    for cards in deals.tolist():
        for table, size in ((tables[1], 3), (tables[2], 4)):
            number, _ = trained._find_board(tuple(DECK[card] for card in cards[4:4 + size]))
            if size == 3:
                board, same = _flops()[number]
            else:
                board = turns[number]
                same = [suits for suits in trained.SUIT_ORDERS
                        if sorted(trained._rename(card, suits) for card in board[:3])
                        == sorted(board[:3]) and trained._rename(board[3], suits) == board[3]]
            make_symmetric(table, board, number, same)
    for table, name in zip(tables, trained.GROUPS):
        table.tofile(folder / name)
    training = Training(folder)
    training.save_as(0)
    strategy = TrainedStrategy(folder)
    for cards in deals:
        names = [DECK[card] for card in cards]
        hands, board = (names[:2], names[2:4]), names[4:]
        groups, winner = look_up(training, cards)
        for player, hand in enumerate(hands):
            assert groups[player] == [strategy.card_group(tuple(hand), tuple(board[:size])).number
                                      for size in (0, 3, 4, 5)]
        first, second = (eval7.evaluate([EVAL7[card] for card in hand + board]) for hand in hands)
        assert winner == (first > second) - (first < second)


def test_river_groups_have_the_numbers_that_slumbot2019_gives_them(tmp_path):
    """Otherwise a folder from `run_tcfr` would go on with regrets of the wrong hands."""
    table = np.full(train._library.train_river_size(), 1981, dtype=np.uint16)
    train._library.train_river_margins(table)
    assert len(np.unique(table)) == 1950 + 1  # with the mark for places that no hand has
    groups = train.number_rivers(table)
    # The list that `pokerbot.trained` made from slumbot2019's own file of 5.5 GB.
    assert hashlib.sha256(groups.astype("<i4").tobytes()).hexdigest() == (
        "f3a166e1dbb43eec2ed8699fbb597bde404f73452a1a3c6feeffb79a4c8e46a5")

    # The same by hand for the first few boards.
    first = {}
    for board in islice(trained.different_boards("river"), 20):
        found = trained.margins(tuple(sorted(DECK[card] for card in board)))
        for hand in sorted(found, key=lambda hand: trained.hand_number(hand, board)):
            first.setdefault(found[hand], len(first))
    assert len(first) > 30
    assert {margin: groups[margin + 990] for margin in first} == first

    # Training writes this list into a folder without one.
    folder = write_folder(tmp_path / "game", Trainer(1), river=0)
    Training(folder)
    assert (np.load(folder / trained.RIVER_GROUPS) == groups).all()


def test_deals_are_fair():
    cards = deals_of(5, 100_000)
    assert (np.sort(cards)[:, 1:] > np.sort(cards)[:, :-1]).all()  # nine different ones
    for place in cards.T:
        assert np.bincount(place, minlength=52) == pytest.approx(100_000 / 52, rel=0.12)
    assert (deals_of(6, 100) != cards[:100]).any()


def test_trees_with_too_many_actions_are_refused():
    """Fold, call and up to six raises are fine, for both ways of training."""
    def nodes_with(raises):
        trainer = Trainer(1, lambda level: set(range(4, 4 + raises)) if level == 2 else {200})
        return train.nodes_of(exact.Tree(trained.read_tree(b"".join(trainer.records))[0]))

    assert nodes_with(6)["count"].max() == train.MOST_ACTIONS
    with pytest.raises(ValueError, match="9 actions"):
        nodes_with(7)


# Regrets.

def test_regrets_are_stored_like_the_trainer_does(tmp_path):
    training = Training(write_folder(tmp_path, Trainer(1)))
    byte, short, below = train.stored_amounts()
    assert (byte[[49, 51, 60, 250, 255]] == [49, 52, 70, 10640, 13140]).all()
    assert (short[[32767, 32769, 40960, 65535]] == [32767, 32770, 49152, 278464]).all()

    def store(street, amount, seed=1):
        return train._library.train_store(ctypes.byref(training.job), seed, street, int(amount))

    rng = Random(2)
    for street, amounts in ((1, byte), (2, short)):
        last = len(amounts) - 1
        for code in {*rng.sample(range(last), 200), 0, last}:
            # A few of the larger amounts have two codes.
            assert amounts[store(street, amounts[code])] == amounts[code]
        assert store(street, amounts[-1] + 12345) == last
        for amount in rng.sample(range(int(amounts[-1])), 30):
            found = [int(amounts[store(street, amount, seed)]) for seed in range(2000)]
            low, high = min(found), max(found)
            assert low <= amount <= high and len(set(found)) <= 2
            assert np.mean(found) == pytest.approx(amount, abs=0.1 * (high - low) + 1e-9)


def test_large_numbers_stay_below_the_limit(tmp_path):
    """Regrets before the flop and the averages have four bytes, which a long run could fill."""
    limit = 2_000_000_000
    training = Training(write_folder(tmp_path, Trainer(1)))
    for player in range(2):
        training.regrets[0, player][:] = limit
        for street in range(4):
            training.played[street, player][:] = limit
    for node in training._arrays["nodes"]:
        if node["kind"] == exact.ACTS and node["street"] == 0:  # the first action is the best
            rows = training.regrets[0, int(node["player"])][node["first"]:]
            rows[:GROUPS * node["count"]:node["count"]] = 0
    train._library.train_run(ctypes.byref(training.job), 1, 3200)
    for player in range(2):
        regrets = training.regrets[0, player]
        assert regrets.max() == limit and regrets.min() == 0
        for street in range(4):
            played = training.played[street, player]
            assert played.min() == limit // 2 and played.max() <= limit  # halved when full


class SlowTraining:
    """The same rules for one deal at a time, with exact regrets in a dictionary."""

    def __init__(self, training, root):
        self.training, self.root = training, root
        self.regrets, self.played, self.changes = {}, {}, {}
        self.visits = 0

    def learn(self, deals, me):
        """All of these deals see the same regrets, and then change them together."""
        self.changes, self.me = {}, me
        for number, cards in deals:
            place = number % 40
            self.averages = place == 0
            self.everything = ("preflop flop turn river" if place == 0 else "preflop river"
                               if place >= 38 else "flop river" if place >= 31 else "turn river")
            self.groups, winner = look_up(self.training, cards)
            self.sign = -winner if me else winner
            self.visits = 0
            self.value(self.root, (2, 1))
            assert self.visits <= self.training.job.most_visits
        for key, changes in self.changes.items():
            self.regrets[key] -= np.sum(changes, axis=0)
            self.regrets[key] -= self.regrets[key].min()

    def value(self, node, paid):
        """What the learning player wins. `paid` is what each player has put in."""
        if not node.branches:
            return self.sign * node.level
        if len(node.branches) == 1:
            return self.value(node.branches[0], paid)
        self.visits += 1
        street = STREETS.index(node.street)
        key = street, node.player, node.start, self.groups[node.player][street]
        regrets = self.regrets.setdefault(key, np.zeros(len(node.branches), dtype=int))
        best = int(np.argmin(regrets))

        def after(action):
            if node.is_fold and action == node.is_call:
                return -paid[self.me] if node.player == self.me else paid[1 - self.me]
            branch = node.branches[action]
            level = node.level if action == 0 else branch.level
            return self.value(branch, (paid[0], level) if node.player else (level, paid[1]))

        if node.player != self.me:
            if self.averages:
                self.played.setdefault(key, np.zeros(len(regrets), dtype=int))[best] += 1
            return after(best)
        close = np.sort(regrets)[1] - regrets[best] < 2000
        if not close and node.street not in self.everything.split():
            return after(best)
        values = np.array([after(action) for action in range(len(regrets))])
        self.changes.setdefault(key, []).append(values - values[best])
        return values[best]


def test_training_follows_the_rules(tmp_path):
    """Small bets keep the flop's regrets below 50, where storing them does not round."""
    hands = GROUPS, 300_000, GROUPS, GROUPS
    trainer = Trainer(1, lambda level: {level + 2, level + 4})
    folder = write_folder(tmp_path, trainer, hands[:3])
    training = Training(folder)
    root, _ = trained.read_tree((folder / trained.TREE).read_bytes())
    slow = SlowTraining(training, root)
    rng = np.random.default_rng(4)
    waiting = [root]
    # Start with some large regrets off the flop, so that actions are left out as well.
    for node in waiting:
        waiting += node.branches
        street, count = STREETS.index(node.street), len(node.branches)
        if count < 2 or street == 1:
            continue
        rows = rng.choice([0, 7, 1990, 2010, 30_000], (GROUPS, count))
        rows[np.arange(GROUPS), rng.integers(0, count, GROUPS)] = 0
        first = node.start * GROUPS
        training.regrets[street, node.player][first:first + rows.size] = rows.ravel()
        for group, row in enumerate(rows):
            slow.regrets[street, node.player, node.start, group] = row

    training.job.side_by_side = 8
    deals = list(enumerate(deals_of(9, 160), 1))
    for i in range(0, len(deals), 8):
        first = deals[i][0] // 40 % 2
        for me in (first, 1 - first):
            slow.learn(deals[i:i + 8], me)
    assert train._library.train_run(ctypes.byref(training.job), 9, len(deals)) == len(deals)
    seen = 0
    for (street, player, start, group), regrets in slow.regrets.items():
        first = start * hands[street] + group * len(regrets)
        there = slice(first, first + len(regrets))
        assert training.regrets[street, player][there].tolist() == regrets.tolist()
        if street == 1:
            assert max(regrets) < 50
        played = slow.played.get((street, player, start, group), np.zeros(len(regrets)))
        assert training.played[street, player][there].tolist() == played.tolist()
        seen += played.sum()
    assert seen == sum(int(table.sum()) for table in training.played.values()) > 20


# Whole folders.

@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = write_folder(tmp_path_factory.mktemp("game") / "game", Trainer(1), river=0)
    training = Training(folder)
    assert training.stage == -1
    training.run(640_000, workers=2)
    training.save()
    return folder


def test_each_piece_is_trained_once_with_new_cards(folder, monkeypatch):
    calls = []

    class Library:
        @staticmethod
        def train_run(job, seed, count):
            calls.append((seed, count))
            return count

    training = Training(folder)
    monkeypatch.setattr(train, "_library", Library)
    assert training.run(4 * train.PIECE + 1, workers=2) == 5 * train.PIECE
    assert training.run(2 * train.PIECE, workers=3) == 2 * train.PIECE
    monkeypatch.undo()
    assert [count for _, count in calls] == [train.PIECE] * 7
    assert len({deals_of(seed, 5).tobytes() for seed, _ in calls}) == 7


def test_threads_share_the_deals(folder):
    """One deal in 40 counts once in the first situation, whoever learns."""
    training = Training(folder)
    root = training._arrays["nodes"][0]
    first = training.played[0, int(root["player"])][:GROUPS * int(root["count"])]
    assert 0.99 * 16_000 < first.sum() <= 16_000  # threads lose a few


def test_a_failed_save_leaves_no_half_stage(folder, tmp_path):
    training = Training(write_folder(tmp_path / "game", Trainer(1), river=0))
    training.save_as(0)
    before = {path.name for path in training.folder.iterdir()}
    last = list(training.played)[-1]

    class Full:
        def tofile(self, path):
            path.write_bytes(b"half")
            raise OSError("No space left on device")

    training.played[last] = Full()
    with pytest.raises(OSError, match="No space"):
        training.save_as(1)
    new = {path.name for path in training.folder.iterdir()} - before
    assert new and all(name.endswith(".part") for name in new)
    assert trained.latest_stage(training.folder) == 0


def test_training_goes_on_from_the_last_stage(folder, tmp_path):
    first, second = Training(folder), Training(folder)
    assert first.stage == 0 and any(table.any() for table in first.regrets.values())
    assert sum(int(first.played[0, player].sum()) for player in range(2)) >= 640_000 / 40
    assert first.run(1) == train.PIECE
    assert first.stage == 1
    assert (first.played[1, 0] != second.played[1, 0]).any()
    assert not list(folder.glob("*.part"))


def test_training_makes_a_strategy_stronger(few_cards, tmp_path):  # noqa: F811
    """Only on the river, where the groups here are by strength. The threads do the deals in another
    order each time, and what a random grouping learns on earlier streets varies a lot with that."""
    folder = write_folder(tmp_path / "game", Trainer(1))
    np.save(folder / trained.RIVER_GROUPS, np.arange(1981) * 12 // 1981)
    training = Training(folder)

    def worst_case():
        training.save_as(0)
        return exact.worst_case(TrainedStrategy(folder), "river", flops=3)[0].rate

    train._library.train_run(ctypes.byref(training.job), 1, 3200)  # hardly anything
    weak = worst_case()
    training.run(640_000, workers=2)
    assert worst_case() < weak / 2  # 65 runs gave 19 at most, against 54


def test_wrong_files_are_refused(folder, tmp_path):
    other = write_folder(tmp_path / "other", Trainer(1), river=0)
    np.save(other / trained.RIVER_GROUPS, np.where(np.arange(1981) == 990, -1, 0))
    with pytest.raises(ValueError, match="no group"):
        Training(other)
    (other / trained.RIVER_GROUPS).unlink()
    for path in folder.glob("*.x.0.0.*"):
        (other / path.name).write_bytes(path.read_bytes())
    short = other / train.REGRETS.format(street=1, stage=0, player=1, kind="c")
    short.write_bytes(short.read_bytes()[1:])
    with pytest.raises(ValueError, match="does not match"):
        Training(other)


# The command line.

def command(*args):
    return [sys.executable, "-m", "pokerbot.train", *map(str, args)]


def test_the_command_trains_and_saves(tmp_path):
    folder = write_folder(tmp_path / "game", Trainer(1), river=0)
    done = subprocess.run(command(folder, "--deals", 0.3, "--stages", 2, "--workers", 2),
                          capture_output=True, text=True)
    assert "Stage 0: 0.3 million deals" in done.stdout and "Stage 1:" in done.stdout, done.stderr
    assert trained.latest_stage(folder) == 1
    TrainedStrategy(folder)


def test_ctrl_c_stops_at_once_and_saves_nothing(tmp_path):
    folder = write_folder(tmp_path / "game", Trainer(1), river=0)
    process = subprocess.Popen(command(folder, "--deals", 1e6, "--workers", 2),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               # A shell's background jobs ignore Ctrl-C, and pass that on.
                               preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    assert "GB of memory" in process.stdout.readline()
    process.send_signal(signal.SIGINT)
    _, message = process.communicate(timeout=20)
    assert message.startswith("Stopped.") and process.returncode
    assert not list(folder.glob("sumprobs*"))


@pytest.mark.parametrize("args, message", [
    (["--deals", 0], "above zero"), (["--workers", 0], "above zero"), ([], "betting_tree"),
])
def test_mistakes_are_explained(tmp_path, args, message):
    done = subprocess.run(command(tmp_path, *args), capture_output=True, text=True)
    assert done.returncode and message in done.stderr and "Traceback" not in done.stderr


# The C part.

def test_a_c_part_with_another_layout_is_not_used(monkeypatch):
    path = exact.find_part("pokerbot._train")
    assert train.load_library(path)

    class Changed(ctypes.Structure):
        _fields_ = [*train._Job._fields_, ("new", ctypes.c_int64)]

    monkeypatch.setattr(train, "_Job", Changed)
    assert train.load_library(path) is None


def test_a_missing_c_part_is_explained(folder, monkeypatch):
    monkeypatch.setattr(train, "_library", None)
    with pytest.raises(RuntimeError, match="C compiler"):
        Training(folder)

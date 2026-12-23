"""The reader for our own slumbot2019 strategies, on a tiny made-up training folder."""

from itertools import combinations
from random import Random
from struct import pack

import numpy as np
import pytest

from pokerbot import trained
from pokerbot.attack import Attacker, measure
from pokerbot.cards import COMBOS, DECK, compare
from pokerbot.match import play_match
from pokerbot.opponents import OPPONENTS, GtoBot
from pokerbot.table import CALL, CHECK, FOLD, STREETS, Action, Hand
from pokerbot.trained import CARD, TrainedStrategy, hand_number, read_raise, river_margins

GROUPS = 5  # groups per street in the made-up training


class Trainer:
    """Writes a betting tree the way slumbot2019 does, with half-pot, pot and all-in raises.

    Two raises are allowed per street. Every situation with a choice gets random totals.
    """

    def __init__(self):
        self.records, self.numbers = [], {}
        self.rows = {}  # {line of play: (street, player, totals)}, with lines like "cc/r4c/"
        self.sums = {(street, player): [] for street in range(4) for player in (0, 1)}
        self.rng = np.random.default_rng(1)
        self.add("", street=0, player=1, level=2, raises=0, to_act=2)

    def add(self, line, street, player, level, raises, to_act):
        options = []
        if level < 200:
            sizes = {level + level, level + 2 * level, 200} if raises < 2 else set()
            options = sorted(size for size in sizes if size == 200 or size < 100)
        can_fold = raises > 0 or line == ""
        number = self.numbers.get((street, player), 0)
        self.numbers[street, player] = number + 1
        count = 1 + can_fold + len(options)
        self.records.append(pack("<IHHHBB", number, level, count, 1 + 2 * can_fold + 8 * street,
                                 player, 2))
        if count > 1:
            totals = self.rng.integers(0, 50, (GROUPS, count))
            totals[0] = 0  # training never reached the first group
            self.rows[line] = totals
            self.sums[street, player].append(totals)
        if to_act == 2:
            self.add(line + "c", street, 1 - player, level, raises, 1)
        elif street < 3:
            self.add(line + "c/", street + 1, 0, level, 0, 2)
        else:
            self.end(level, street)
        if can_fold:
            self.end(level, street)
        for size in options:
            self.add(f"{line}r{size}", street, 1 - player, size, raises + 1, 1)

    def end(self, level, street):
        self.records.append(pack("<IHHHBB", 0, level, 0, 8 * street, 255, 1))


@pytest.fixture(scope="module")
def trainer():
    return Trainer()


@pytest.fixture(scope="module")
def folder(trainer, tmp_path_factory):
    folder = tmp_path_factory.mktemp("trained")
    (folder / trained.TREE).write_bytes(b"".join(trainer.records))
    rng = np.random.default_rng(2)
    for name, hands, dtype in zip(trained.GROUPS, (1326, 1755 * 1176, 63193 * 1128),
                                  ("<u2", "<i4", "<u2")):
        rng.integers(0, GROUPS, hands, dtype=dtype).tofile(folder / name)
    np.save(folder / trained.RIVER_GROUPS, np.arange(2 * 990 + 1) % GROUPS)
    for (street, player), totals in trainer.sums.items():
        data = np.concatenate([part.ravel() for part in totals]).astype("<i4")
        data.tofile(folder / trained.SUMS.format(street=street, stage=0, player=player))
    return folder


@pytest.fixture(scope="module")
def strategy(folder):
    return TrainedStrategy(folder)


def deal(cards="As Kd 7c 2h Ts 9s 2c Kh 3h", button=0):
    return Hand(cards.split(), button)


def play(actions, button=0):
    """A hand after some actions: numbers are raises in chips, "-" is a check or call."""
    hand = deal(button=button)
    for action in actions:
        hand.act(hand.view().passive if action == "-" else Action("raise", action))
    return hand


# Cards. The expected numbers come from slumbot2019's own code, run on random deals.

@pytest.mark.parametrize("hole, board, number, hand", [
    ("Ac 9d", "6d 5h 4h", 82, 1106),
    ("8s 7d", "Qh Qd 8c", 1048, 345),
    ("4s 3d", "Td 9h 3s", 538, 40),
    ("Td 4d", "Ac 5h 5c", 1412, 506),
    ("Ac 9d", "6d 5h 4h Kc", 2942, 1060),
    ("9c 8c", "Qd 6h 3c 5c", 30234, 374),
    ("Ks Kc", "Tc 9s 7s 5s", 19723, 860),
    ("Td 4d", "Ac 5h 5c 7c", 50848, 475),
])
def test_numbers_match_the_trainer(hole, board, number, hand):
    board = tuple(board.split())
    found, suits = trained._find_board(board)
    assert found == number
    renamed = [trained._rename(CARD[card], suits) for card in board]
    assert hand_number([trained._rename(CARD[c], suits) for c in hole.split()], renamed) == hand


def test_every_different_board_has_a_number():
    assert sum(1 for _ in trained.different_boards("flop")) == 1755
    assert sum(1 for _ in trained.different_boards("turn")) == 63193


def test_hand_numbers_cover_every_hand_once():
    board = (3, 17, 40, 51)
    holes = combinations([card for card in range(52) if card not in board], 2)
    assert sorted(hand_number(hole, board) for hole in holes) == list(range(1128))


def test_renaming_suits_changes_nothing(folder):
    """With the file replaced by hand numbers, renamed deals must find an equivalent hand."""
    rng = Random(3)
    for size in (3, 4):
        for _ in range(100):
            cards = rng.sample(DECK, size + 2)
            suits = dict(zip("cdhs", rng.sample("cdhs", 4)))
            renamed = [card[0] + suits[card[1]] for card in cards]
            shuffled = rng.sample(renamed[2:5], 3) + renamed[5:]  # the order dealt on the flop
            number, order = trained._find_board(tuple(cards[2:]))
            other, other_order = trained._find_board(tuple(shuffled))
            assert number == other
            # The two hands may differ, but only by a suit change that keeps the board.
            first, second = ({trained._rename(CARD[c], o) for c in hole}
                             for hole, o in ((cards[:2], order), (renamed[:2], other_order)))
            stored = next(b for i, b in enumerate(trained.different_boards(STREETS[size - 2]))
                          if i == number)
            assert any({trained._rename(c, s) for c in first} == second
                       and sorted(trained._rename(c, s) for c in stored[:3]) == sorted(stored[:3])
                       and all(trained._rename(c, s) == c for c in stored[3:])
                       for s in trained.SUIT_ORDERS)


def test_river_margins_count_wins_minus_losses():
    rng = Random(4)
    for _ in range(3):
        cards = rng.sample(DECK, 7)
        hole, board = tuple(cards[:2]), tuple(cards[2:])
        rest = [card for card in DECK if card not in cards]
        expected = sum(compare(hole, other, board) for other in combinations(rest, 2))
        high, low = sorted((CARD[card] for card in hole), reverse=True)
        margins = river_margins(board)
        assert margins[high, low] == expected
        assert len(margins) == 1081


def test_card_groups_come_from_the_right_file(strategy, folder):
    preflop, flop, turn = (np.fromfile(folder / name, dtype=dtype)
                           for name, dtype in zip(trained.GROUPS, ("<u2", "<i4", "<u2")))
    assert strategy.card_group(("9d", "Ac"), ()) == preflop[hand_number((CARD["Ac"], CARD["9d"]))]
    assert strategy.card_group(("9d", "Ac"), ("6d", "5h", "4h")) == flop[82 * 1176 + 1106]
    assert strategy.card_group(("9d", "Ac"), ("4h", "6d", "5h", "Kc")) == turn[2942 * 1128 + 1060]
    # Nothing beats a royal flush, so its margin is the largest one.
    royal = strategy.card_group(("As", "Ks"), ("2c", "Qs", "Js", "Ts", "3d"))
    assert royal == (990 + 990) % GROUPS


# Betting.

def line_of(hand):
    """The trainer's name for a hand's betting so far, if every size was trained."""
    line, contributed = "", [0, 0]
    contributed[hand.button], contributed[1 - hand.button] = 50, 100
    for event in hand.history:
        if hasattr(event, "action"):
            contributed[event.seat] += event.paid
            kind = event.action.kind
            line += f"r{contributed[event.seat] // 50}" if kind == "raise" else "c"
        else:
            line += "/"
    return line


def test_trained_betting_is_followed_exactly(strategy, trainer):
    rng = Random(5)
    seen = set()
    for number in range(400):
        hand = Hand.deal(rng, number % 2)
        while not hand.finished:
            view = hand.view()
            line = line_of(hand)
            spot = strategy.spot(view)
            group = strategy.card_group(view.hole, view.board)
            decision = strategy.decide(view)
            totals = trainer.rows[line][group]
            assert spot.source == "exact" and len(set(spot.actions)) == len(totals)
            assert decision.actions == spot.actions
            if totals.sum():
                assert decision.source == "exact"
                assert decision.probabilities == pytest.approx(totals / totals.sum())
            else:
                assert decision.source == "untrained"
                assert decision.probability(view.passive) == 1
            seen.add((view.street, view.seat == view.button, decision.source))
            hand.act(rng.choice([a for a in spot.actions if a.kind != "fold"]))
    assert len(seen) == 16


def test_actions_are_in_chips_for_the_street(strategy):
    hand = play([])
    assert strategy.spot(hand.view()).actions == (
        CALL, FOLD, Action("raise", 200), Action("raise", 300), Action("raise", 10_000))
    hand = play([300, "-", "-"])  # 300 each before the flop, then a check on the flop
    assert strategy.spot(hand.view()).actions == (
        CHECK, Action("raise", 300), Action("raise", 600), Action("raise", 9_700))


@pytest.mark.parametrize("raised_to, trained_level", [
    (150, 4),  # smaller than every trained size
    (200, 4), (300, 6),
    # Between half the pot and the pot, sizes up to 5/7 of the pot count as half the pot.
    (242, 4), (243, 6),
    # Between the pot and all in (49.5 pots), the change is at 2.85 pots.
    (669, 6), (670, 200), (9_999, 200), (10_000, 200),
])
def test_other_sizes_are_read_as_the_nearest_trained_one(strategy, raised_to, trained_level):
    assert read_raise(strategy.root, 100, raised_to).level == trained_level
    if raised_to >= 200:
        spot = strategy.spot(play([raised_to]).view())
        assert spot.node.level == trained_level
        assert spot.source == ("exact" if raised_to in (200, 300, 10_000) else "translated")


def test_our_raises_fit_the_real_pot(strategy):
    spot = strategy.spot(play([240]).view())  # read as 200
    assert spot.node.level == 4
    assert spot.actions == (CALL, FOLD, Action("raise", 480), Action("raise", 720),
                            Action("raise", 10_000))
    # The next street goes on from the trained line, with bets that fit the real pot.
    spot = strategy.spot(play([240, "-"]).view())
    assert (spot.node.street, spot.node.level) == ("flop", 4)
    assert spot.actions == (CHECK, Action("raise", 240), Action("raise", 480),
                            Action("raise", 9_760))


def test_too_many_raises_are_read_as_one_bet(strategy, trainer):
    # Two raises are trained. The third comes from the big blind, who can only raise after a
    # call: the line is a call and one large raise.
    hand = play([200, 400, 800, 1_600])
    spot = strategy.spot(hand.view())
    assert spot.source == "shortened"
    assert spot.node.player == 1 and spot.node.level == 200
    assert spot.actions == (CALL, FOLD)
    hand = play([200, 400, 600])  # from the button, it is a single opening raise
    spot = strategy.spot(hand.view())
    assert spot.source == "shortened" and spot.node.player == 0


def test_play_goes_on_after_a_bet_that_was_read_as_all_in(strategy, trainer):
    hand = play([2_000, "-"])
    spot = strategy.spot(hand.view())
    # The trained flops start with 2, 4, 6, 8, 12, 18 ... small blinds from each player.
    starts = strategy._starts["flop"]
    closest = min({node.level for node in starts}, key=lambda level: abs(np.log(level / 40)))
    assert spot.node.level == closest and spot.source == "translated"
    same = [node for node in starts if node.level == closest]
    totals = {node: strategy._sums["flop", 0][node.start * GROUPS:(node.start + len(
        node.branches)) * GROUPS].sum() for node in same}
    assert totals[spot.node] == max(totals.values())
    assert strategy.decide(hand.view()).actions[0] == CHECK


def test_raises_become_calls_when_nobody_can_raise(strategy):
    hand = play([10_000])
    spot = strategy.spot(hand.view())
    assert spot.actions == (CALL, FOLD)


def test_equal_actions_are_joined(strategy):
    """Close to all in, two trained raises can be the same legal raise."""
    rng = Random(6)
    for number in range(300):
        hand = Hand.deal(rng, number % 2)
        while not hand.finished:
            view = hand.view()
            decision = strategy.decide(view)
            assert len(set(decision.actions)) == len(decision.actions)
            assert sum(decision.probabilities) == pytest.approx(1)
            if view.can_raise and rng.random() < 0.7:
                hand.act(view.raise_to(view.min_raise_to + int(rng.expovariate(1 / 800))))
            else:
                hand.act(view.passive)


def test_decide_all_matches_decide(strategy):
    hand = play([300, "-"])
    view = hand.view()
    actions, table = strategy.decide_all(view)
    assert table.shape == (1326, len(actions))
    for i in Random(7).sample(range(1326), 60):
        hole = COMBOS[i]
        if set(hole) & set(view.board):
            assert not table[i].any()
        else:
            spot = strategy.spot(view)
            row = strategy.decide_for(spot, strategy.card_group(hole, view.board))
            assert tuple(table[i]) == row.probabilities


def test_only_public_actions_and_own_cards_matter(strategy):
    one, other = deal("As Kd 7c 2h Ts 9s 2c Kh 3h"), deal("As Kd Qc Qh Ts 9s 2c 4h 5h")
    for hand in (one, other):
        hand.act(Action("raise", 300))
        hand.act(CALL)
        hand.act(CHECK)
    assert strategy.decide(one.view()) == strategy.decide(other.view())


@pytest.mark.parametrize("name", OPPONENTS)
def test_every_action_is_legal_against(strategy, name):
    match = play_match(GtoBot(strategy), OPPONENTS[name](), deals=15, seed=8)
    assert match.result.hands == 30


@pytest.mark.parametrize("unknown_sizes", [False, True])
def test_the_attacker_can_attack_it(strategy, unknown_sizes):
    result, pairs = measure(Attacker(strategy, "turn", unknown_sizes), hands=8, seed=9)
    assert len(pairs) == 4 and result.hands == 8


# Files.

def test_the_last_stage_is_used(folder, tmp_path):
    for path in folder.iterdir():
        (tmp_path / path.name).symlink_to(path)
    for street in range(4):
        for player in (0, 1):
            old = folder / trained.SUMS.format(street=street, stage=0, player=player)
            new = np.fromfile(old, dtype="<i4")
            new[:] = 1
            new.tofile(tmp_path / trained.SUMS.format(street=street, stage=12, player=player))
    decision = TrainedStrategy(tmp_path).decide(deal().view())
    assert decision.probabilities == pytest.approx([0.2] * 5)


def test_checksums_cover_the_files_in_use(strategy, folder):
    assert set(strategy.checksums()) == {path.name for path in folder.iterdir()}
    assert len(strategy.checksums()) == 13


def test_missing_and_mismatched_files_are_reported(folder, tmp_path):
    with pytest.raises(FileNotFoundError, match="pokerbot.trained"):
        TrainedStrategy(tmp_path)
    for path in folder.iterdir():
        (tmp_path / path.name).symlink_to(path)
    name = trained.SUMS.format(street=2, stage=0, player=1)
    (tmp_path / name).unlink()
    np.zeros(10, dtype="<i4").tofile(tmp_path / name)
    with pytest.raises(ValueError, match="does not match"):
        TrainedStrategy(tmp_path)


def test_a_folder_without_training_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="no trained strategy"):
        trained.latest_stage(tmp_path)


def test_trees_that_share_situations_are_refused():
    first = pack("<IHHHBB", 0, 2, 1, 1, 1, 2)
    with pytest.raises(ValueError, match="not supported"):
        trained.read_tree(first + pack("<IHHHBB", 0, 2, 1, 1, 1, 2))
    end = pack("<IHHHBB", 0, 2, 0, 0, 255, 1)
    with pytest.raises(ValueError, match="unread"):
        trained.read_tree(first + end + end)


def test_prepare_finds_the_group_of_each_strength(tmp_path):
    """The trainer numbers strengths in the order they appear in its file."""
    numbers, raw = {}, []
    boards = [board for board, _ in zip(trained.different_boards("river"), range(25))]
    for board in boards:
        margins = river_margins(tuple(DECK[card] for card in board))
        by_number = {hand_number(hole, board): margin for hole, margin in margins.items()}
        raw += [numbers.setdefault(by_number[i], len(numbers)) for i in range(1081)]
    np.array(raw, dtype="<u2").tofile(tmp_path / trained.RIVER_GROUPS_RAW)
    trained.prepare(tmp_path)
    table = np.load(tmp_path / trained.RIVER_GROUPS)
    assert {margin - 990: group for margin, group in enumerate(table) if group >= 0} == numbers

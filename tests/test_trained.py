"""The reader for our own slumbot2019 strategies, on a tiny made-up training folder."""

import json
import os
import shlex
import subprocess
import sys
from argparse import Namespace
from itertools import combinations
from pathlib import Path
from random import Random
from struct import pack

import numpy as np
import pytest

from pokerbot import __main__, calibrate, cli, sessions, trained
from pokerbot.attack import Attacker, measure
from pokerbot.cards import DECK, compare
from pokerbot.match import play_match
from pokerbot.opponents import OPPONENTS, GtoBot, strength
from pokerbot.stacks import AnyStack
from pokerbot.strategy import rule_action
from pokerbot.table import CALL, CHECK, FOLD, STACK, STREETS, Action, Hand
from pokerbot.trained import CARD, TrainedStrategy, hand_number, read_raise, margins

GROUPS = 5  # groups per street in the made-up training


class Trainer:
    """Writes a betting tree the way slumbot2019 does, with half-pot, pot and all-in raises.

    Every situation with a choice gets random totals.
    """

    def __init__(self, most_raises=2, sizes=None, stack=200):
        self.stack = stack  # in small blinds
        self.most_raises = most_raises  # on each street
        self.sizes = sizes or (lambda level: {2 * level, 3 * level, stack})
        self.records, self.numbers = [], {}
        self.rows = {}  # {line of play: (street, player, totals)}, with lines like "cc/r4c/"
        self.sums = {(street, player): [] for street in range(4) for player in (0, 1)}
        self.rng = np.random.default_rng(1)
        self.add("", street=0, player=1, level=2, raises=0, to_act=2)

    def add(self, line, street, player, level, raises, to_act):
        options = []
        if level < self.stack:
            sizes = self.sizes(level) if raises < self.most_raises else set()
            options = sorted(size for size in sizes if size == self.stack or 2 * size < self.stack)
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


def write_training(trainer, folder):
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
def trainer():
    return Trainer()


@pytest.fixture(scope="module")
def folder(trainer, tmp_path_factory):
    return write_training(trainer, tmp_path_factory.mktemp("trained"))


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


def test_margins_count_wins_minus_losses():
    rng = Random(4)
    for _ in range(3):
        cards = rng.sample(DECK, 7)
        hole, board = tuple(cards[:2]), tuple(cards[2:])
        rest = [card for card in DECK if card not in cards]
        expected = sum(compare(hole, other, board) for other in combinations(rest, 2))
        high, low = sorted((CARD[card] for card in hole), reverse=True)
        found = margins(board)
        assert found[high, low] == expected
        assert len(found) == 1081


@pytest.mark.parametrize("size", [3, 4, 5])
def test_strength_is_the_share_of_random_hands_behind(strategy, size):
    cards = Random(5).sample(DECK, 2 + size)
    hole, board = tuple(cards[:2]), tuple(cards[2:])
    assert strategy.card_group(hole, board).strength == pytest.approx(strength(hole, board))


def test_card_groups_come_from_the_right_file(strategy, folder):
    preflop, flop, turn = (np.fromfile(folder / name, dtype=dtype)
                           for name, dtype in zip(trained.GROUPS, ("<u2", "<i4", "<u2")))

    def number(hole, board):
        return strategy.card_group(tuple(hole.split()), tuple(board.split())).number

    assert number("9d Ac", "") == preflop[hand_number((CARD["Ac"], CARD["9d"]))]
    assert number("9d Ac", "6d 5h 4h") == flop[82 * 1176 + 1106]
    assert number("9d Ac", "4h 6d 5h Kc") == turn[2942 * 1128 + 1060]
    # Nothing beats a royal flush, so its margin is the largest one.
    assert number("As Ks", "2c Qs Js Ts 3d") == (990 + 990) % GROUPS


def test_a_strength_missing_from_the_river_table_is_reported(folder):
    strategy = TrainedStrategy(folder)
    strategy._river_groups = strategy._river_groups.copy()
    strategy._river_groups[-1] = -1
    with pytest.raises(ValueError, match="margin of 990"):
        strategy.card_group(("As", "Ks"), ("2c", "Qs", "Js", "Ts", "3d"))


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
            totals = trainer.rows[line][group.number]
            assert spot.source == "exact" and len(set(spot.actions)) == len(totals)
            assert decision.actions == spot.actions
            if totals.sum():
                assert decision.source == "exact"
                assert decision.probabilities == pytest.approx(totals / totals.sum())
            else:
                assert decision.source == "rule"
                expected = rule_action(view, spot.actions, group.strength)
                assert decision.probability(expected) == 1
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


def readings_of(spot):
    return [(reading.node.level, round(reading.share, 4), reading.never_folds)
            for reading in spot.readings]


# Pot shares count the call first: 100 to call into 200 makes a raise to 200 half the pot. The
# trained sizes are half the pot, the pot, and all in, which is 49.5 pots here.
@pytest.mark.parametrize("raised_to, expected", [
    (200, [(4, 1, False)]),
    (300, [(6, 1, False)]),
    (10_000, [(200, 1, False)]),
    (240, [(4, 0.5294, False), (6, 0.4706, False)]),  # 0.3 * 1.5 / (0.5 * 1.7)
    (299, [(4, 0.0075, False), (6, 0.9925, False)]),
    (700, [(6, 0.4794, False), (200, 0.5206, False)]),  # 46.5 * 2 / (48.5 * 4)
    (150, [(4, 0.4, True), (4, 0.6, False)]),  # 0.25 / (0.5 * 1.25)
])
def test_other_sizes_are_a_mix_of_the_nearest_trained_ones(strategy, raised_to, expected):
    found = read_raise(strategy.root, 100, raised_to, 10_000)
    assert [(node.level, round(share, 4), flag) for node, share, flag in found] == expected
    if raised_to >= 200:
        spot = strategy.spot(play([raised_to]).view())
        assert readings_of(spot) == expected
        assert spot.source == ("exact" if len(expected) == 1 else "translated")


def test_decisions_mix_the_trained_rows(strategy, trainer):
    view = play([240]).view()
    spot = strategy.spot(view)
    # Actions of both trained rows, in chips that fit the real pot. All in is in both.
    assert spot.actions == (CALL, FOLD, Action("raise", 480), Action("raise", 720),
                            Action("raise", 10_000))
    decision = strategy.decide_for(spot, trained.CardGroup(3, 0.5))
    rows = [trainer.rows[line][3] / trainer.rows[line][3].sum() for line in ("r4", "r6")]
    share = 0.3 * 1.5 / (0.5 * 1.7)
    assert decision.probabilities == pytest.approx(share * rows[0] + (1 - share) * rows[1])
    assert decision.source == "translated"


def test_an_untrained_row_leaves_the_decision_to_the_other_one(trainer, folder):
    strategy = TrainedStrategy(folder)
    sums = strategy._sums["preflop", 0] = np.array(strategy._sums["preflop", 0])
    node = strategy.root.raises[0]
    sums[node.start * GROUPS + 3 * 5:][:5] = 0
    spot = strategy.spot(play([240]).view())
    row = trainer.rows["r6"][3]
    decision = strategy.decide_for(spot, trained.CardGroup(3, 0.5))
    assert decision.probabilities == pytest.approx(row / row.sum())


def test_small_raises_make_us_fold_less(strategy, trainer):
    # The smallest trained bet is half the pot. This one is 100 into 600.
    spot = strategy.spot(deal_after([300, "-", 100]))
    row = trainer.rows["r6c/r12"][3]
    share = (0.5 - 1 / 6) / (0.5 * (1 + 1 / 6))
    decision = strategy.decide_for(spot, trained.CardGroup(3, 0.5))
    assert decision.probability(FOLD) == pytest.approx((1 - share) * row[1] / row.sum())
    assert decision.probability(CALL) == pytest.approx((row[0] + share * row[1]) / row.sum())


def deal_after(actions):
    return play(actions).view()


def test_later_streets_go_on_from_every_reading(strategy):
    spot = strategy.spot(deal_after([240, "-"]))
    assert readings_of(spot) == [(4, 0.5294, False), (6, 0.4706, False)]
    assert {reading.node.street for reading in spot.readings} == {"flop"}
    assert spot.actions == (CHECK, Action("raise", 240), Action("raise", 480),
                            Action("raise", 9_760))


def test_the_shares_of_two_raises_multiply(strategy):
    # The second raise, from 240 to 600, is 3/4 of the pot: 3/7 half the pot and 4/7 the pot.
    first = 0.3 * 1.5 / (0.5 * 1.7)
    spot = strategy.spot(deal_after([240, 600]))
    assert [reading.node.level for reading in spot.readings] == [8, 12, 12, 18]
    assert [reading.share for reading in spot.readings] == pytest.approx(
        [first * 3 / 7, first * 4 / 7, (1 - first) * 3 / 7, (1 - first) * 4 / 7])


def test_readings_that_are_all_in_are_dropped_when_play_goes_on(strategy):
    # 440 is read as 300 or as all in. After a call, only the first can have a flop.
    spot = strategy.spot(deal_after([440, "-"]))
    assert readings_of(spot) == [(6, 1, False)]
    assert spot.source == "translated"


@pytest.mark.parametrize("raised_to, source", [(449, "translated"), (451, "jumped")])
def test_a_street_needs_a_trained_pot_of_similar_size(strategy, raised_to, source):
    # The surviving reading has 300 in from each player, 1.5 times less than 450.
    assert strategy.spot(deal_after([raised_to, "-"])).source == source


def test_the_depth_is_right_after_a_large_bet_and_call(strategy):
    # Only 2% of this bet is read as 300. Playing on as if 9,700 were behind would be wrong.
    spot = strategy.spot(deal_after([9_000, "-"]))
    assert spot.source == "jumped" and len(spot.readings) == 1
    largest = max(node.level for node in strategy._starts["flop"])
    assert spot.readings[0].node.level == largest > 6
    assert spot.actions[-1] == Action("raise", 1_000)


@pytest.mark.parametrize("first", [200, 240])
def test_too_many_raises_are_read_as_one_bet(strategy, first):
    # Two raises are trained. The third is the button's, so it stands for an opening raise. From
    # 100 to 900 is 4 pots.
    spot = strategy.spot(deal_after([first, 480, 900]))
    share = round((49.5 - 4) * 2 / (48.5 * 5), 4)
    assert readings_of(spot) == [(6, share, False), (200, round(1 - share, 4), False)]
    assert spot.source == "shortened"
    assert {reading.node.player for reading in spot.readings} == {0}
    # The fourth is then the second raise of the shorter betting: 7/18 of the pot.
    spot = strategy.spot(deal_after([first, 480, 900, 1_600]))
    assert readings_of(spot) == [(12, 0.16, True), (12, 0.84, False)]
    assert spot.source == "shortened"
    assert {reading.node.player for reading in spot.readings} == {1}


def test_an_extra_raise_by_the_second_player_follows_a_check(strategy):
    spot = strategy.spot(deal_after(["-", "-", "-", 200, 400, 600]))
    assert spot.source == "shortened"
    # The first player checked, and now faces one bet of 3 pots. All in is 49.5 pots.
    assert {(r.node.player, r.node.level) for r in spot.readings} == {(0, 6), (0, 200)}


def test_too_many_raises_are_measured_from_the_real_pot(strategy):
    # Each player has 240 in at the start of the flop, and 480 more goes in: one pot. The two
    # trained flops start from 200 and 300, where the same chips would be other pot shares.
    spot = strategy.spot(deal_after([240, "-", 160, 320, 480]))
    assert spot.source == "shortened"
    assert [(r.node.level, r.never_folds) for r in spot.readings] == [(12, False), (18, False)]


def test_the_best_trained_of_the_closest_pots_stands_in(strategy):
    hand = play([300, 900, "-", 1_800, "-", 6_000, "-"])  # 900, 2,700 and 8,700 each
    spot = strategy.spot(hand.view())
    assert spot.view.street == "river" and max(spot.view.contributed) == 8_700
    assert spot.source == "jumped" and len(spot.readings) == 1
    node = spot.readings[0].node
    starts = strategy._starts["river"]
    assert node.level == min((n.level for n in starts), key=lambda n: abs(np.log(n / 174)))
    same = [strategy._training(other) for other in starts if other.level == node.level]
    assert strategy._training(node) == max(same) > min(same)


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


def test_a_negative_total_is_reported(folder):
    strategy = TrainedStrategy(folder)
    sums = strategy._sums["preflop", 1] = np.array(strategy._sums["preflop", 1])
    sums[:] = -1
    with pytest.raises(ValueError, match="too large"):
        strategy.decide(deal().view())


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
        found = margins(tuple(DECK[card] for card in board))
        by_number = {hand_number(hole, board): margin for hole, margin in found.items()}
        raw += [numbers.setdefault(by_number[i], len(numbers)) for i in range(1081)]
    np.array(raw, dtype="<u2").tofile(tmp_path / trained.RIVER_GROUPS_RAW)
    trained.prepare(tmp_path)
    table = np.load(tmp_path / trained.RIVER_GROUPS)
    assert {margin - 990: group for margin, group in enumerate(table) if group >= 0} == numbers
    raw[-1] = max(raw) + 1  # the last hand's strength now has two groups
    np.array(raw, dtype="<u2").tofile(tmp_path / trained.RIVER_GROUPS_RAW)
    with pytest.raises(ValueError, match="same strength"):
        trained.prepare(tmp_path)


def test_the_command_lines_play_it(folder, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))

    def run(module, *args):
        monkeypatch.setattr(sys, "argv", ["pokerbot", *args, "--trained", str(folder),
                                          "--workers", "1"])
        module.main()
        return capsys.readouterr().out

    play = ["match", "--opponent", "maniac", "--adapt", "--session", "4", "--hands", "16"]
    with pytest.raises(FileNotFoundError, match=f"calibrate --trained {folder}"):
        run(__main__, *play)  # the published strategy's habits would not do
    assert f"habits-trained-{folder.name}.json" in run(calibrate, "--hands", "20")
    assert "over 16 hands" in run(__main__, *play)
    assert "maniac" in run(sessions, "--opponent", "maniac", "--sessions", "2", "--hands", "4",
                           "--players", "baseline", "adapting", "--save", str(tmp_path / "out"))
    saved = json.loads((tmp_path / "out").read_text())
    assert saved["trained"] == str(folder) and "gaps" not in saved


def test_the_current_folder_has_a_name_too(folder, monkeypatch):
    monkeypatch.chdir(folder)
    assert cli.strategy_label(Namespace(trained=Path("."), gaps=None)) == f"trained-{folder.name}"


def test_the_command_to_run_first_can_be_pasted(folder, tmp_path):
    spaced = tmp_path / "our strategy"
    spaced.symlink_to(folder)
    with pytest.raises(FileNotFoundError) as error:
        calibrate.load_prior(TrainedStrategy(spaced), "trained-missing")
    assert shlex.split(str(error.value).split("`")[1])[3:5] == ["--trained", str(spaced)]


@pytest.mark.parametrize("command", [["pokerbot", "match", "--adapt"], ["pokerbot.sessions"]])
def test_missing_habits_give_a_short_message(folder, tmp_path, command):
    done = subprocess.run([sys.executable, "-m", *command, "--trained", folder], text=True,
                          capture_output=True, env=os.environ | {"POKERBOT_DATA": str(tmp_path)})
    assert done.returncode == 1 and done.stderr.startswith("Run `python -m pokerbot.calibrate")
    assert len(done.stderr.splitlines()) == 1


def test_it_plays_shorter_stacks_with_the_wrapper(strategy):
    wrapped, rng = AnyStack(strategy), Random(6)
    for number in range(150):
        hand = Hand.deal(rng, number % 2, rng.randint(51, STACK))
        while not hand.finished:  # an illegal action would raise an error
            hand.act(wrapped.decide(hand.view()).pick(rng))

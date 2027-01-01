"""Strategies for other stack sizes, on tiny made-up training folders."""

import json
from argparse import Namespace
from dataclasses import replace
from random import Random

import numpy as np
import pytest

from pokerbot.adapting import calibrate
from pokerbot.adapting.adaptive import AdaptiveBot
from pokerbot.game.cards import COMBOS, DECK, preflop_class
from pokerbot.game.public import record_hand
from pokerbot.game.table import CALL, FOLD, Action, Hand
from pokerbot.measuring import games
from pokerbot.shared import cli
from pokerbot.solving.search import SearchStrategy, Settings
from pokerbot.strategies import depths, pushfold, trained
from pokerbot.strategies.betting_tree import read_raise, situations
from pokerbot.strategies.depths import DepthStrategy, nearest_stack, pack
from pokerbot.strategies.stacks import AnyStack
from pokerbot.strategies.trained import TrainedStrategy, stack_in_play



from test_trained import Trainer, write_training

SIZES = (10, 20, 100)  # in big blinds


@pytest.fixture(scope="module")
def trainings(tmp_path_factory):
    return {size: write_training(Trainer(stack=2 * size), tmp_path_factory.mktemp(f"trained-{size}"))
            for size in SIZES}


@pytest.fixture(scope="module")
def folder(trainings, tmp_path_factory):
    folder = tmp_path_factory.mktemp("sizes")
    for training in trainings.values():
        pack(training, folder)
    return folder


@pytest.fixture(scope="module")
def strategy(folder):
    return DepthStrategy(folder)


def hand(stack, actions=()):
    """A hand after some actions: numbers are raises in chips, "-" is a check or call."""
    result = Hand("As Kd 7c 2h Ts 9s 2c Kh 3h".split(), 0, stack)
    for action in actions:
        result.act(result.view().passive if action == "-" else Action("raise", action))
    return result


@pytest.mark.parametrize("stack, size", [
    (1, 1_000), (100, 1_000), (1_000, 1_000), (1_414, 1_000), (1_415, 2_000), (2_000, 2_000),
    (4_472, 2_000), (4_473, 10_000), (10_000, 10_000), (50_000, 10_000)])
def test_the_nearest_size_is_measured_as_a_ratio(stack, size):
    assert nearest_stack((1_000, 2_000, 10_000), stack) == size


def test_the_smaller_stack_counts():
    """Both seats have the same stack at our own table, so make a view where they differ."""
    view = replace(hand(1_000).view(), stacks=(19_000, 900))
    assert stack_in_play(view) == 1_000


def test_the_stack_in_play_stays_the_same_during_a_hand():
    for actions in ((), (300,), (300, "-"), (300, "-", 400), (1_000,)):
        assert stack_in_play(hand(1_000, actions).view()) == 1_000


def test_packing_keeps_every_chance(strategy, trainings):
    for size, training in trainings.items():
        original, packed = TrainedStrategy(training), strategy.sizes[size * 100]
        for node in situations(original.root):
            twin = next(n for n in situations(packed.root)
                        if (n.street, n.player, n.start) == (node.street, node.player, node.start))
            assert original._training(node) == packed._training(twin)
            for group in range(5):
                before, after = (np.array(s._row(n, group), dtype=float)
                                 for s, n in ((original, node), (packed, twin)))
                if not before.sum():
                    assert not after.sum()
                else:
                    assert after / after.sum() == pytest.approx(before / before.sum(), abs=0.5 / 255 * len(before))


def test_packing_in_blocks_changes_nothing(trainings, folder, tmp_path, monkeypatch):
    monkeypatch.setattr(depths, "BLOCK", 2)
    target = pack(trainings[10], tmp_path)
    for path in target.iterdir():
        assert path.read_bytes() == (folder / "10bb" / path.name).read_bytes()


def test_packing_again_replaces_the_size(trainings, tmp_path):
    (tmp_path / "10bb").mkdir()
    (tmp_path / "10bb" / "old").write_text("old")
    (tmp_path / "partial").mkdir()  # left by a run that was stopped
    (tmp_path / "partial" / "rest").write_text("rest")
    pack(trainings[10], tmp_path)
    assert not (tmp_path / "10bb" / "rest").exists()
    assert not (tmp_path / "10bb" / "old").exists() and not (tmp_path / "partial").exists()
    assert list(DepthStrategy(tmp_path).sizes) == [1_000]


def test_sizes_must_share_card_groups(trainings, tmp_path):
    pack(trainings[10], tmp_path)
    other = tmp_path / "training"
    other.mkdir()
    for path in trainings[20].iterdir():
        (other / path.name).symlink_to(path)
    (other / trained.RIVER_GROUPS).unlink()
    np.save(other / trained.RIVER_GROUPS, (np.arange(2 * 990 + 1) + 1) % 5)
    with pytest.raises(ValueError, match="differs"):
        pack(other, tmp_path)


def test_totals_that_are_too_large_are_refused(trainings, tmp_path):
    for path in trainings[10].iterdir():
        (tmp_path / path.name).symlink_to(path)
    name = trained.SUMS.format(street=3, stage=0, player=1)
    (tmp_path / name).unlink()
    sums = np.fromfile(trainings[10] / name, dtype="<i4")
    sums[-1] = -5
    sums.tofile(tmp_path / name)
    with pytest.raises(ValueError, match="too large"):
        pack(tmp_path, tmp_path / "packed")


def test_missing_and_mismatched_files_are_reported(folder, tmp_path):
    with pytest.raises(FileNotFoundError, match="no trained stack sizes"):
        DepthStrategy(tmp_path)
    (tmp_path / "groups").symlink_to(folder / "groups")
    (tmp_path / "10bb").mkdir()
    for path in (folder / "10bb").iterdir():
        (tmp_path / "10bb" / path.name).symlink_to(path)
    broken = tmp_path / "10bb" / "river-0.chances"
    broken.unlink()
    broken.write_bytes(b"123")
    with pytest.raises(ValueError, match="does not match"):
        DepthStrategy(tmp_path)


@pytest.mark.parametrize("stack, size", [(900, 1_000), (3_000, 2_000), (10_000, 10_000)])
def test_decisions_come_from_the_nearest_size(strategy, stack, size):
    for actions in ((), (200,), (200, "-")):
        view = hand(stack, actions).view()
        # Hands of every group, so that rows of the wrong size cannot match by chance.
        for hole in [combo for combo in COMBOS if not set(combo) & set(view.board)][::100]:
            spot, group = strategy.spot(view), strategy.card_group(hole, view.board)
            right = strategy.sizes[size]
            expected = right.decide_for(right.spot(view), right.card_group(hole, view.board))
            assert strategy.decide_for(spot, group) == expected
    assert strategy.decide(view) == strategy.sizes[size].decide(view)


@pytest.mark.parametrize("stack", [700, 1_337, 2_600])
def test_all_in_uses_the_real_stack(strategy, stack):
    spot = strategy.spot(hand(stack).view())
    assert spot.actions[-1] == Action("raise", stack)
    assert spot.source == "exact"


@pytest.mark.parametrize("stack", [700, 1_337, 2_600])
def test_an_all_in_is_read_as_all_in_at_any_stack(strategy, stack):
    spot = strategy.spot(hand(stack, (stack,)).view())
    (reading,) = spot.readings
    assert reading.node.is_all_in and not reading.never_folds
    assert spot.actions == (CALL, FOLD)


def test_a_raise_beyond_the_stack_is_all_in(strategy):
    root = strategy.sizes[1_000].root  # raises to 4, 6 and 20 small blinds
    # With 260 chips, the raise to 300 is all in as well, and 250 lies between it and 200.
    assert [node.level for node, _, _ in read_raise(root, 100, 250, 260)] == [4, 6]
    shares = [share for _, share, _ in read_raise(root, 100, 250, 260)]
    # 200, 250 and 260 raise by 0.5, 0.75 and 0.8 times the pot.
    assert shares == pytest.approx([0.05 * 1.5 / (0.3 * 1.75), 1 - 0.05 * 1.5 / (0.3 * 1.75)])


@pytest.mark.parametrize("push_fold", [0, 400])
def test_random_hands_at_random_stacks(folder, push_fold):
    """Every choice is legal, and blinds above the stack do not change how the betting is read."""
    strategy, rng, sources = DepthStrategy(folder, push_fold), Random(7), set()
    for number in range(600):
        stack = rng.choice([rng.randint(1, 120), rng.randint(100, 3_000), rng.randint(1, 10_000)])
        game = Hand(rng.sample(DECK, 9), number % 2, stack)
        raised = False
        while not game.finished:
            view = game.view()
            decision = strategy.decide(view)
            assert sum(decision.probabilities) == pytest.approx(1)
            sources.add(decision.source)
            if not raised and decision.source != "push or fold":
                # Blinds and calls are read exactly only while the pot is a trained one.
                assert decision.source in ("exact", "rule") or stack < 100
            action = decision.pick(rng)
            if view.can_raise and rng.random() < 0.3:
                action = view.raise_to(rng.randint(view.min_raise_to, view.max_raise_to))
            raised |= action.kind == "raise"
            game.act(action)  # refuses anything illegal
    assert {"exact", "translated", "rule"} <= sources
    assert ("push or fold" in sources) == bool(push_fold)


def test_a_stack_below_the_big_blind_only_calls_or_folds(folder):
    """No betting can come before this decision, so capped blinds never have to be read."""
    game = hand(70)
    spot = DepthStrategy(folder, push_fold=0).spot(game.view())
    assert (spot.actions, spot.source) == ((CALL, FOLD), "exact")
    game.act(CALL)
    assert game.finished


@pytest.mark.parametrize("hole", ["Ah Ad", "7h 2c", "Kh 4c"])
def test_very_short_stacks_go_all_in_or_fold_as_solved(strategy, hole):
    hole = tuple(hole.split())
    place = pushfold.CLASS_INDEX[preflop_class(hole)]
    for stack in (150, 400):
        push, call = pushfold.solve(stack)
        for actions, chances in (((), push), ((stack,), call)):
            spot = strategy.spot(hand(stack, actions).view())
            decision = strategy.decide_for(spot, strategy.card_group(hole, ()))
            assert decision.source == "push or fold"
            assert decision.probabilities[1] == pytest.approx(chances[place])
    assert strategy.decide(hand(401).view()).source != "push or fold"
    assert strategy.decide(hand(400, ("-",)).view()).source != "push or fold"


def test_a_situation_trained_very_often_is_packed(trainings, tmp_path):
    """The totals of one row can add up to more than 32 bits hold."""
    for path in trainings[10].iterdir():
        (tmp_path / path.name).symlink_to(path)
    name = trained.SUMS.format(street=0, stage=0, player=1)
    (tmp_path / name).unlink()
    np.full_like(np.fromfile(trainings[10] / name, dtype="<i4"), 2_000_000_000).tofile(tmp_path / name)
    size = DepthStrategy(pack(tmp_path, tmp_path / "packed").parent).sizes[1_000]
    even = round(255 / len(size.root.branches))
    assert list(size._row(size.root, 2)) == [even] * len(size.root.branches)
    assert size._training(size.root) == 2_000_000_000 * 5 * len(size.root.branches)


def test_the_trained_option_takes_one_size_or_several(folder, trainings):
    several = cli.make_strategy(Namespace(gaps=None, trained=folder))
    assert isinstance(several, DepthStrategy)
    one = cli.make_strategy(Namespace(gaps=None, trained=trainings[100]))
    assert isinstance(one, AnyStack) and isinstance(one.base, TrainedStrategy)


@pytest.mark.parametrize("first", ["turn", "flop"])
@pytest.mark.parametrize("stack, size", [(900, 10), (2_600, 20), (10_000, 100)])
def test_solving_works_with_several_sizes(folder, strategy, trainings, tmp_path, stack, size, first):
    """Before solving, the bot plays the nearest size, and expects the same of the other player."""
    bot = cli.make_strategy(Namespace(gaps=None, trained=folder, solve=first))
    assert bot.settings.first_street == first
    bot.settings = Settings(first, flop_rounds=1, turn_rounds=2, turn_cards=1, river_rounds=2)
    alone = SearchStrategy(DepthStrategy(pack(trainings[size], tmp_path).parent), bot.settings)
    rng, solved = Random(stack), 0
    for number in range(20):
        game = Hand(rng.sample(DECK, 9), number % 2, stack)
        while not game.finished:
            view = game.view()
            decision = bot.decide(view)
            assert decision == alone.decide(view)
            if view.street == "preflop" or view.street == "flop" != first:
                assert decision == strategy.decide(view)
            else:
                assert decision.source == "solved"
                solved += 1
            game.act(rng.choice([a for a in decision.actions if a != FOLD]))
    assert solved


def test_one_size_that_is_not_100_blinds_must_be_packed(trainings):
    """Alone, it would be played as if it had been made for 100 big blinds."""
    with pytest.raises(SystemExit, match="trained for 20 big blinds each. Pack it"):
        cli.make_strategy(Namespace(gaps=None, trained=trainings[20]))


def test_whole_games_with_several_sizes(folder, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("sys.argv", [
        "games", "--trained", str(folder), "--opponent", "itself", "--sessions", "2",
        "--stacks", "10", "30", "--workers", "1", "--save", str(tmp_path / "out")])
    games.main()
    assert "won" in capsys.readouterr().out
    assert json.loads((tmp_path / "out").read_text())["trained"] == str(folder)


def test_habits_are_kept_for_a_folder_with_several_sizes(folder, strategy, tmp_path, monkeypatch):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    for played in (strategy, AnyStack(strategy.sizes[10_000])):
        with pytest.raises(FileNotFoundError, match="calibrate --trained"):
            calibrate.load_prior(played, "trained-ours")
    calibrate.measure_prior(strategy, 20).save(calibrate.prior_path("trained-ours"))
    assert calibrate.load_prior(strategy, "trained-ours").table


def test_habits_need_the_size_they_are_measured_at(trainings, tmp_path):
    small = DepthStrategy(pack(trainings[20], tmp_path).parent)
    for measure in (lambda: calibrate.measure_prior(small, 20),
                    lambda: calibrate.load_prior(small, "trained-ours")):
        with pytest.raises(SystemExit, match="no size for 100 big blinds"):
            measure()


def test_the_adapting_bot_can_play_every_size(strategy):
    prior, rng = calibrate.measure_prior(strategy, 20), Random(3)
    bot = AdaptiveBot.fresh(strategy, prior)
    for number, stack in enumerate((300, 1_000, 1_700, 5_000, 10_000) * 3):
        bot.new_hand()
        game = Hand(rng.sample(DECK, 9), number % 2, stack)
        while not game.finished:
            view = game.view()
            game.act(bot.act(view, rng) if view.seat == 0 else strategy.decide(view).pick(rng))
        bot.hand_over(record_hand(game, 0))


def test_checksums_cover_every_file(strategy, folder):
    files = {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()}
    assert set(strategy.checksums()) == files


def test_the_command_packs_and_lists_the_sizes(trainings, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["depths", str(tmp_path), "--add",
                                     str(trainings[20]), str(trainings[10])])
    depths.main()
    assert "near 10, 20 big blinds" in capsys.readouterr().out

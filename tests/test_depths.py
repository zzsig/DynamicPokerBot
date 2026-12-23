"""Strategies for other stack sizes, on tiny made-up training folders."""

from dataclasses import replace
from random import Random

import numpy as np
import pytest

from pokerbot import depths, trained
from pokerbot.depths import DepthStrategy, nearest_stack, pack
from pokerbot.table import CALL, FOLD, Action, Hand
from pokerbot.trained import TrainedStrategy, read_raise, stack_in_play
from test_trained import Trainer, write_training

SIZES = (10, 20, 100)  # in big blinds


@pytest.fixture(scope="module")
def trainings(tmp_path_factory):
    return {size: write_training(Trainer(2 * size), tmp_path_factory.mktemp(f"trained-{size}"))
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


def with_stack(view, stack):
    """The same decision with other stacks: one for both seats, or one for each."""
    each = stack if isinstance(stack, tuple) else (stack, stack)
    stacks = tuple(chips - paid for chips, paid in zip(each, view.contributed))
    high = view.street_bets[view.seat] + min(each) - view.contributed[view.seat]
    return replace(view, stacks=stacks, max_raise_to=high, min_raise_to=min(view.min_raise_to, high))


def first_view():
    return Hand("As Kd 7c 2h Ts 9s 2c Kh 3h".split(), 0).view()


@pytest.mark.parametrize("stack, size", [
    (1, 1_000), (100, 1_000), (1_000, 1_000), (1_414, 1_000), (1_415, 2_000), (2_000, 2_000),
    (4_472, 2_000), (4_473, 10_000), (10_000, 10_000), (50_000, 10_000)])
def test_the_nearest_size_is_measured_as_a_ratio(stack, size):
    assert nearest_stack((1_000, 2_000, 10_000), stack) == size


@pytest.mark.parametrize("stacks, size", [
    ((1_000, 19_000), 1_000), ((19_000, 1_000), 1_000), ((10_000, 10_000), 10_000)])
def test_only_the_smaller_stack_counts(strategy, stacks, size):
    view = with_stack(first_view(), stacks)
    assert stack_in_play(view) == min(stacks)
    assert strategy.nearest(view).stack == size


def test_the_stack_in_play_stays_the_same_during_a_hand():
    hand = Hand.deal(Random(1), 0)
    for action in (Action("raise", 300), CALL):
        hand.act(action)
        assert stack_in_play(hand.view()) == 10_000


def test_packing_keeps_every_chance(strategy, trainings):
    for size, training in trainings.items():
        original, packed = TrainedStrategy(training), strategy.sizes[size * 100]
        for node in trained.situations(original.root):
            twin = next(n for n in trained.situations(packed.root)
                        if (n.street, n.player, n.start) == (node.street, node.player, node.start))
            assert original._training(node) == packed._training(twin)
            for group in range(5):
                before, after = (np.array(s._row(n, group), dtype=float)
                                 for s, n in ((original, node), (packed, twin)))
                if not before.sum():
                    assert not after.sum()
                else:
                    assert after / after.sum() == pytest.approx(before / before.sum(), abs=0.01)


def test_packing_in_blocks_changes_nothing(trainings, folder, tmp_path, monkeypatch):
    monkeypatch.setattr(depths, "BLOCK", 2)
    target = pack(trainings[10], tmp_path)
    for path in target.iterdir():
        assert path.read_bytes() == (folder / "10bb" / path.name).read_bytes()


def test_packing_again_replaces_the_size(trainings, tmp_path):
    (tmp_path / "10bb").mkdir()
    (tmp_path / "10bb" / "old").write_text("old")
    pack(trainings[10], tmp_path)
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


def test_decisions_come_from_the_nearest_size(strategy):
    for stack, size in ((900, 1_000), (3_000, 2_000), (10_000, 10_000)):
        view = with_stack(first_view(), stack)
        assert strategy.decide(view) == strategy.sizes[size].decide(view)
        spot, group = strategy.spot(view), strategy.card_group(view.hole, view.board)
        assert strategy.decide_for(spot, group) == strategy.decide(view)
        actions, table = strategy.decide_all(view)
        assert actions == spot.actions and (table == strategy.sizes[size].decide_all(view)[1]).all()


@pytest.mark.parametrize("stack", [700, 1_337, 2_600])
def test_all_in_uses_the_real_stack(strategy, stack):
    spot = strategy.spot(with_stack(first_view(), stack))
    assert spot.actions[-1] == Action("raise", stack)
    assert spot.source == "exact"


def test_all_in_is_read_as_all_in_at_any_stack(strategy):
    root = strategy.sizes[1_000].root  # raises to 4 and 6 of 20 small blinds
    (node, share, never_folds), = read_raise(root, 100, 700, 700)
    assert node.is_all_in and share == 1 and not never_folds
    # A raise to 6 small blinds would be 300, more than the 260 chips here. All in still wins.
    (node, share, _), = read_raise(root, 100, 260, 260)
    assert node.is_all_in and share == 1


def test_no_raise_is_left_when_the_call_is_all_in(strategy):
    view = first_view()
    view = replace(with_stack(view, 100), min_raise_to=None, max_raise_to=None)
    assert strategy.spot(view).actions == (CALL, FOLD)


def test_checksums_cover_every_file(strategy, folder):
    files = {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()}
    assert set(strategy.checksums()) == files


def test_the_command_packs_and_lists_the_sizes(trainings, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["depths", str(tmp_path), "--add",
                                     str(trainings[20]), str(trainings[10])])
    depths.main()
    assert "near 10, 20 big blinds" in capsys.readouterr().out

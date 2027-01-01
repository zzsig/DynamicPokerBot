"""The model that looks for a leak in strong play."""

import math

import numpy as np
import pytest

from pokerbot.adapting.leak_model import LeakModel, leaking
from pokerbot.adapting.opponent_model import OpponentModel
from pokerbot.adapting.player_types import (
    BLIND, NEAR_BASELINE, SPOTS, hand_steps, kind_of, player_types, spot_of,
)
from pokerbot.adapting.rates import legal_mask
from pokerbot.game.boards import board_table, combo_index
from pokerbot.game.cards import COMBOS
from pokerbot.game.public import HandRecord, PublicState
from pokerbot.opponents.scripted import OPPONENTS
from players import (
    EVEN, ON_RIVER, RIVER, Caller, OfType, Passive, hands_against, leaks_of, learned, make_prior,
    raised, river,
)


def test_a_leak_turns_the_same_share_of_actions_into_others_with_every_hand():
    before = np.array([0.5, 0.2, 0.3])
    assert (leaking(1, 1) == np.eye(3)).all()
    assert leaking(0.4, 1) @ before == pytest.approx([0.2, 0.5, 0.3])  # 60% of the folds become calls
    assert leaking(1, 0.4) @ before == pytest.approx([0.5, 0.38, 0.12])
    assert leaking(2, 1) @ before == pytest.approx([0.6, 0.1, 0.3])  # half of the calls become folds
    assert leaking(1, 2) @ before == pytest.approx([0.5, 0.1, 0.4])
    assert leaking(0.4, 2) @ before == pytest.approx([0.2, 0.25, 0.55])
    for folds in LeakModel.FACTORS:
        for raises in LeakModel.FACTORS:
            assert leaking(folds, raises).sum(axis=0) == pytest.approx(1)
            assert leaking(folds, raises).min() >= 0


def test_the_leak_model_starts_close_to_strong_play():
    model = LeakModel(make_prior())
    for state in (raised(), river(), river(600)):
        assert model.leak(state, 1).sum(axis=0) == pytest.approx(1)
        assert model.leak(state, 1).diagonal().min() > 0.75
        difference = model.by_step(state, 1) - model.by_step(state, 1, leaks=False)
        assert 0 < np.abs(difference).max() < 0.15


def test_a_hidden_hand_is_weighed_by_the_hands_that_were_likely_and_a_shown_one_is_known():
    state, weights = river(600), np.random.default_rng(1).random(len(COMBOS))
    weights *= board_table(RIVER).possible
    weights /= weights.sum()
    steps, shown = hand_steps(RIVER), ("Jc", "9c")
    kind, size = kind_of(state, 1)
    strong = player_types(make_prior()).strong_rules(kind, size)
    for cards in (None, shown):
        hands = weights if cards is None else np.eye(len(COMBOS))[combo_index(shown)]
        for action in range(3):
            model = LeakModel(make_prior())
            model.learn(HandRecord(0, 0, ("As", "Ah"), (), cards), [(state, weights, action, 0.5)])
            logs = model._logs[spot_of(kind)]
            for strategy, number in ((0, 0), (1, 10), (3, 48)):
                leak = leaking(LeakModel.FACTORS[number // 7], LeakModel.FACTORS[number % 7])
                chance = hands @ (leak @ strong[:, strategy][:, steps])[action]
                assert logs[strategy, number] == pytest.approx(math.log(chance))


def test_what_a_spot_says_about_leaks_follows_bayes():
    """Compare with going through every leak that could show in most spots, one by one."""
    model, rng = LeakModel(make_prior()), np.random.default_rng(1)
    for spot in SPOTS[:4]:
        model._logs[spot] = rng.normal(0, 2, model._logs[spot].shape)
    tied = [spot for spot in SPOTS if spot != BLIND]
    expected = {spot: np.zeros(model._logs[spot].shape) for spot in tied}
    expected[BLIND] = np.exp(model._logs[BLIND]) * model._start
    for common, start in enumerate(model._start):
        fits = {spot: np.exp(model._logs[spot]) * model._in_a_spot[common] for spot in tied}
        for spot in tied:
            others = math.prod(fits[other].sum() for other in tied if other != spot)
            expected[spot] += start * others * fits[spot]
    for spot, chances in model._shares().items():
        assert chances == pytest.approx(expected[spot] / expected[spot].sum())


def test_the_starting_chances_add_up_and_favour_simple_leaks():
    model = LeakModel(make_prior())
    chance = dict(zip([(f, r) for f in range(-3, 4) for r in range(-3, 4)], model._start))
    assert sum(chance.values()) == pytest.approx(1) and chance[0, 0] == model.LEAKY
    assert model._in_a_spot.sum(axis=1) == pytest.approx(1)
    assert chance[1, 0] > chance[2, 0] > chance[3, 0] > chance[3, 3]
    assert chance[2, 0] > chance[1, 1] and chance[2, 0] == pytest.approx(chance[-2, 0])


def test_a_leak_carries_over_to_other_spots_until_they_show_something_else():
    model, record = LeakModel(make_prior()), HandRecord(0, 1, ("As", "Ah"), (), None)
    start, bet = model.leak(river(600), 1)[0, 1], river(600)
    for _ in range(40):
        model.learn(record, [(raised(), EVEN, 0, 0.4)])
    assert model.leak(raised(), 1)[0, 1] > 0.6  # most of the calls became folds
    carried = model.leak(bet, 1)[0, 1]
    assert start + 0.2 < carried < model.leak(raised(), 1)[0, 1]
    for _ in range(40):
        model.learn(record, [(bet, ON_RIVER, 1, 0.4)])
    assert model.leak(bet, 1)[0, 1] < 0.05 and model.leak(bet, 1)[0, 0] < 0.5
    assert model.leak(raised(), 1)[0, 1] > 0.6


def test_a_leak_in_one_spot_is_kept_apart_from_the_others():
    """Few people make the same mistake everywhere, so what one spot shows can differ from all others."""
    model, record = LeakModel(make_prior()), HandRecord(0, 1, ("As", "Ah"), (), None)
    for _ in range(40):
        for action in (0, 1, 1):  # about as often as strong players fold
            model.learn(record, [(river(600), ON_RIVER, action, 0.4)])
        model.learn(record, [(raised(), EVEN, 0, 0.4)])
    assert model.leak(raised(), 1)[0, 1] > 0.6 and model.leak(river(600), 1)[0, 1] < 0.15


def test_the_first_action_of_a_hand_is_style_and_no_leak():
    model, record = LeakModel(make_prior()), HandRecord(0, 1, ("As", "Ah"), (), None)
    start, first = LeakModel(make_prior()), PublicState(1)
    for _ in range(40):
        model.learn(record, [(first, EVEN, 0, 0.4)])
    assert model.leak(first, 1)[0, 1] > 0.6
    # It is part of the strong play that the read is compared with, and says nothing about other spots.
    assert model.by_step(first, 1, leaks=False) == pytest.approx(model.by_step(first, 1))
    for state in (raised(), river(), river(600)):
        assert model.leak(state, 1) == pytest.approx(start.leak(state, 1))
        assert model.by_step(state, 1, leaks=False) == pytest.approx(start.by_step(state, 1, leaks=False))


def test_strong_play_follows_the_strategy_that_the_player_is_like():
    """The first and the last differ most, on the button. The others are too alike to tell in 150 hands."""
    def known(state):  # strategy, step of strength, action
        return player_types(make_prior()).strong_rules(*kind_of(state, 1)).transpose(1, 2, 0)

    new, first = LeakModel(make_prior()), PublicState(1)
    assert new.by_step(raised(), 1, leaks=False) == pytest.approx(known(raised()).mean(axis=0), abs=1e-6)
    for strategy in (0, 3):
        model = leaks_of(OfType(NEAR_BASELINE, 1, strategy), 150)
        now, before = (np.abs(read.by_step(first, 1, leaks=False) - known(first)[strategy]).sum()
                       for read in (model, new))
        assert now < 0.3 * before and model._shares()[BLIND].sum(axis=1)[strategy] > 0.8


def test_strong_play_only_says_what_one_of_the_strategies_would_do():
    """Also of someone with a leak."""
    strong = player_types(make_prior()).strong_rules(*kind_of(raised(), 1))
    play = leaks_of(Caller(NEAR_BASELINE, 1), 150).by_step(raised(), 1, leaks=False).T
    assert (play > strong.min(axis=1) - 1e-6).all() and (play < strong.max(axis=1) + 1e-6).all()


def test_strong_play_knows_when_no_raise_is_possible(monkeypatch):
    model, state = LeakModel(make_prior()), PublicState(1)
    assert model.by_step(state, 1, leaks=False)[:, 2].max() > 0.5
    monkeypatch.setattr(PublicState, "can_raise", lambda self, seat: False)
    for leaks in (True, False):
        assert model.by_step(state, 1, leaks)[:, 2].max() == 0


def test_strong_play_answers_a_large_bet_with_fewer_hands_than_a_small_one():
    """Also when one model is asked about both."""
    model, small, large = LeakModel(make_prior()), river(200), river(2000)
    assert kind_of(small, 1)[0] == kind_of(large, 1)[0]
    for leaks in (True, False):
        folds = [model.by_step(bet, 1, leaks)[:, 0].mean() for bet in (small, large)]
        assert folds[0] < folds[1] - 0.1


def test_strong_play_is_followed_with_the_hands_that_strong_players_have():
    model, state = OpponentModel(make_prior()), PublicState(1)
    chances = model.strong_play.chances(state, 1, EVEN)
    expected = model.models["leaks"].by_step(state, 1, leaks=False)[hand_steps(())]
    assert chances == pytest.approx(expected)
    assert chances.shape == (len(EVEN), 3) and chances.sum(axis=1) == pytest.approx(1)


def test_the_kind_of_leak_is_told_from_what_follows_from_it():
    passive, caller = (np.mean([leaks_of(player(NEAR_BASELINE, seed), 150, seed).leak(river(600), 1)
                                for seed in range(2)], axis=0) for player in (Passive, Caller))
    assert passive[1, 2] > 0.4 and passive[1, 0] < 0.1  # raises become calls, but folds don't
    assert caller[1, 0] > 0.5 and caller[1, 2] < 0.2


@pytest.mark.parametrize("name", ["random", "always-all-in", "always-calls"])
def test_strong_play_never_rules_out_a_legal_action(name):
    """Every action is compared with strong play, so nothing may be impossible for it, whatever hands are left."""
    model = learned(OPPONENTS[name](), 60)
    assert all(np.isfinite(gains).all() and gains.any() for gains in model.by_pot.values())
    for record in hands_against(OPPONENTS[name](), 5, seed=9):
        for state, *_ in model.read_record(record).decisions:
            chances = model.strong_play.chances(state, 1, None)
            assert chances[:, legal_mask(state.situation(1)) == 1].min() > 0.001

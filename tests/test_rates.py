"""Beliefs made of rates, and the baseline's own habits."""

import numpy as np
import pytest

from pokerbot.adapting.rates import Prior, habit_chances, style_likelihood, style_means
from pokerbot.game.boards import board_table, combo_index
from pokerbot.game.cards import COMBOS
from pokerbot.game.public import record_hand
from pokerbot.game.table import CALL, CHECK
from players import EVEN, ON_RIVER, RIVER, SITUATIONS, make_prior, play, raise_to, river


@pytest.mark.parametrize("rates", [(0.5, 0.3, 0.2), (0.0, 0.7, 0.3), (0.9, 0.1, 0.0)])
@pytest.mark.parametrize("bluff, loose", [(0.1, 0.1), (0.9, 0.3), (0.0, 1.0)])
def test_chances_match_the_rates_on_average(rates, bluff, loose):
    table = board_table(RIVER)
    weights = np.random.default_rng(1).random(len(COMBOS)) * table.possible
    weights /= weights.sum()
    chances = habit_chances(weights, table.order, np.array(rates), bluff, loose)
    assert weights @ chances == pytest.approx(rates)
    assert chances.min() >= -1e-12 and chances.sum(axis=1) == pytest.approx(1)


def test_strong_hands_raise_and_weak_hands_fold():
    table = board_table(())
    chances = habit_chances(EVEN, table.order, np.array([0.4, 0.4, 0.2]), 0.0, 0.0)
    aces, seven_two = combo_index(("As", "Ah")), combo_index(("7s", "2h"))
    assert chances[aces, 2] == pytest.approx(1) and chances[seven_two, 0] == pytest.approx(1)


def test_hands_are_judged_by_the_board():
    chances = make_prior().chances(river(600), 1, ON_RIVER)
    straight, nothing = chances[combo_index(("Th", "8h"))], chances[combo_index(("Ad", "Ks"))]
    assert straight[0] < nothing[0] and straight[2] > nothing[2]  # before the flop it is the other way round


def test_prior_is_saved_and_loaded(tmp_path):
    prior = make_prior()
    prior.save(tmp_path / "habits.json")
    loaded = Prior.load(tmp_path / "habits.json")
    assert loaded.fingerprint == "test"
    assert all((loaded.rates(name) == prior.rates(name)).all() for name in SITUATIONS)
    assert (loaded.bluff, loaded.loose) == (prior.bluff, prior.loose)


def test_prior_for_a_new_situation_uses_the_group_average():
    prior = make_prior(fold=0.4, up=0.2)
    assert prior.rates("turn bet large")[0] == pytest.approx(0.4, abs=0.1)
    assert prior.rates("turn free after calling")[0] == 0
    assert prior.rates("turn raised all-in")[2] == 0
    assert Prior({}, np.zeros((4, 4))).rates("turn bet large").sum() == pytest.approx(1)


def test_style_likelihood_prefers_the_right_style():
    hand = play(raise_to(300), CALL, *[CHECK, raise_to(300), CALL] * 3)
    table = style_likelihood(make_prior(), record_hand(hand, 0))
    assert table[-1].max() > table[0].max()  # 72 raised on every street: a loose raiser
    assert style_means(table)[0] > 0.5

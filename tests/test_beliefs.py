"""Following a hand with what is believed about the opponent."""

import math

import numpy as np
import pytest

from pokerbot.adapting.beliefs import shown_chance
from pokerbot.adapting.leak_model import LeakModel
from pokerbot.adapting.opponent_model import OpponentModel
from pokerbot.adapting.rates import legal_mask
from pokerbot.adapting.strength_model import StrengthModel
from pokerbot.game.boards import combo_index
from pokerbot.game.cards import COMBOS
from pokerbot.game.public import PublicState, record_hand
from pokerbot.game.table import CALL, FOLD
from pokerbot.opponents.scripted import OPPONENTS, StyleBot
from players import Fixed, hands_against, learned, make_prior, play, raise_to


def test_reading_a_hand_removes_known_cards_and_keeps_weights_valid():
    record = next(r for r in hands_against(Fixed(0.0, 0.3), 50) if r.shown)
    read = make_prior().read_record(record)
    weights, decisions = read.weights, read.decisions
    assert weights.sum() == pytest.approx(1) and weights.min() >= 0
    board = [card for event in record.history if hasattr(event, "cards") for card in event.cards]
    for i in np.flatnonzero(weights):
        assert not set(COMBOS[i]) & set((*record.hole, *board))
    assert weights[combo_index(record.shown)] > 0
    assert decisions and all(0 < chance <= 1 for *_, chance in decisions)
    assert all(before.sum() == pytest.approx(1) for _, before, _, _ in decisions)


def test_no_shown_hand_is_called_impossible():
    weights = np.zeros(len(COMBOS))
    weights[combo_index(("As", "Ah"))] = 1
    assert shown_chance(weights, ("7s", "2h")) == pytest.approx(0.1 / 1326)
    assert shown_chance(weights, ("As", "Ah")) == pytest.approx(0.9 + 0.1 / 1326)


def test_a_raise_makes_strong_hands_more_likely():
    sharp = make_prior()
    sharp.bluff = 0.1
    weights = sharp.read(play(raise_to(300)).history, 1, 0, ("8s", "7h")).weights
    assert weights[combo_index(("Kd", "Kc"))] > 5 * weights[combo_index(("4d", "2c"))]


@pytest.mark.parametrize("make", [lambda: LeakModel(make_prior()), StrengthModel])
def test_chances_are_valid_everywhere(make):
    model = make()
    for record in hands_against(OPPONENTS["random"](), 40):
        decisions = model.read_record(record).decisions
        for state, weights, _, _ in decisions:
            chances = model.chances(state, 1, weights)
            assert chances.min() >= -1e-12 and chances.sum(axis=1) == pytest.approx(1)
            assert (chances[:, legal_mask(state.situation(1)) == 0] == 0).all()
        model.learn(record, decisions)


def test_a_fold_when_checking_is_free_does_not_break_the_model():
    model = OpponentModel(make_prior())
    model.learn(record_hand(play(CALL, FOLD, button=0), 0))  # legal, though checking costs nothing
    assert all(math.isfinite(gain) for gain in model.gains.values())
    for record in hands_against(Fixed(0.9, 0.0), 60):
        model.learn(record)
    assert model.trust == 1


def test_reading_on_equals_reading_at_once():
    model = learned(StyleBot(0.4, 0.8, 0.1, 0.75), 20)
    for beliefs in (model.models["types"], model.models["leaks"], model.models["strength"]):
        for record in hands_against(StyleBot(0.4, 0.8, 0.1, 0.75), 10, seed=5):
            hand = record.button, record.seat, record.hole
            slow = beliefs.read((), *hand)
            for count in range(len(record.history)):
                slow.read(record.history[:count + 1])
            quick = beliefs.read(record.history, *hand)
            assert slow.weights == pytest.approx(quick.weights)
            assert [d[2:] for d in slow.decisions] == [
                (action, pytest.approx(chance)) for _, _, action, chance in quick.decisions]


def test_answers_are_the_hands_times_the_chances():
    model = learned(StyleBot(0.4, 0.8, 0.1, 0.75), 20)
    raised = PublicState(1).after_raise(0, 300)
    for beliefs in (model.models["types"], model.models["leaks"], model.models["strength"]):
        reader = beliefs.read((), 1, 0, ("As", "Kd"))
        answers = reader.answers(raised)
        assert answers.min() >= 0 and answers.sum(axis=1) == pytest.approx(reader.weights)
        assert answers.sum() == pytest.approx(1)
        assert answers[combo_index(("As", "2h"))].sum() == 0  # the bot holds that ace

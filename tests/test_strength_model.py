"""The model of players who follow simple rules."""

import numpy as np
import pytest

from pokerbot.adapting.beliefs import LearningSettings
from pokerbot.adapting.opponent_model import OpponentModel
from pokerbot.adapting.strength_model import StrengthModel
from pokerbot.game.boards import board_table
from pokerbot.game.table import STACK
from pokerbot.opponents.scripted import StyleBot
from players import ON_RIVER, RIVER, Fixed, hands_against, make_prior, river


def test_strength_model_finds_the_limits():
    model = OpponentModel(make_prior(), LearningSettings(memory_hands=1e9)).models["strength"]
    opponent = StyleBot(call_above=0.5, raise_above=0.93, bluff=0, size=0.75)
    for record in hands_against(opponent, 300):
        model.learn(record, model.read_record(record).decisions)
    free, bet = (model.chances(state, 1, ON_RIVER) for state in (river(), river(1200)))
    strength = board_table(RIVER).strength
    weak, middle, strong = (int(np.argmin(np.abs(strength - x))) for x in (0.2, 0.87, 0.99))
    assert free[weak, 2] < 0.1 and free[strong, 2] > 0.9
    assert bet[weak, 0] > 0.9 and bet[middle, 1] > 0.8 and bet[strong, 2] > 0.5


def test_simple_rules_are_read_better_by_strength_than_by_leaks():
    strict, blind = OpponentModel(make_prior()), OpponentModel(make_prior())
    for record in hands_against(StyleBot(0.6, 0.9, 0, 0.75), 120):
        strict.learn(record)
    assert strict.gains["strength"] > strict.gains["leaks"]
    for record in hands_against(Fixed(0.2, 0.5), 120):
        blind.learn(record)
    assert blind.gains["leaks"] > 0 and blind.trust > 0


def test_a_higher_price_makes_more_hands_fold():
    model = StrengthModel()
    folds = [ON_RIVER @ model.chances(river(bet, paid=300), 1, ON_RIVER)[:, 0] for bet in (100, 600, 3000)]
    assert folds[0] < folds[1] < folds[2]


@pytest.mark.parametrize("stacks", [(STACK, 1200), (1200, STACK)])
def test_an_all_in_is_never_raised_whatever_was_asked_before(stacks):
    model = StrengthModel()
    for stack in stacks:
        state = river(600)  # the same price each time
        state.stack = stack  # with 1200 this bet is all in
        raises = model.chances(state, 1, ON_RIVER)[:, 2]
        assert (raises > 0).all() if stack == STACK else (raises == 0).all()

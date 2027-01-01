"""A leak that depends on the hand. The other practice opponents are tested in `test_sessions`."""

from dataclasses import replace

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot.game.boards import board_table
from pokerbot.game.cards import COMBOS
from pokerbot.game.table import CALL, CHECK, FOLD
from pokerbot.opponents.practice import LeakyBot
from test_opponent_model import play, raise_to


def test_a_picky_leak_only_changes_the_hands_it_picks():
    strategy = StubStrategy()
    bot = LeakyBot(strategy, "passive", "fold", 1.0, hands=(0.2, 0.5))
    hand = play(raise_to(300), CALL, CHECK, CHECK, raise_to(600), cards="Ac Kc 7d 7s Ah 9c 4d 2h Js", button=0)
    picked = [0.2 <= strength < 0.5 for strength in board_table(hand.board).strength]
    assert 0.25 < np.mean(picked) < 0.32  # of all hands, 6% hold a board card
    for i in range(0, len(COMBOS), 97):
        view = replace(hand.view(), hole=COMBOS[i])
        plain, played = strategy.decide(view), bot.decide(view)
        if picked[i]:
            assert played.probability(CALL) == 0
            assert played.probability(FOLD) == pytest.approx(plain.probability(FOLD) + plain.probability(CALL))
        else:
            assert played == plain

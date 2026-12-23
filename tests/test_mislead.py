import numpy as np
import pytest

from pokerbot import mislead
from pokerbot.adaptive import AdaptiveBot
from pokerbot.attack import Attacker
from pokerbot.mislead import HABITS, Attack, KnownBot
from pokerbot.opponents import GtoBot
from pokerbot.table import CALL, Action, Hand
from test_adaptive import play_against
from test_opponent_model import Fixed, make_prior

DECK = "7s 2h Ks Kh As Qd 9h Js 3c".split()


def attack(strategy, habit="folds", **options):
    return Attack(strategy, make_prior(), habit, **{"deals": 8, **options})


def test_the_attacker_reads_what_the_bot_has_learned(stub_strategy):
    bot = AdaptiveBot.fresh(stub_strategy, make_prior())
    known = KnownBot(bot)
    view = Hand(DECK, 1)
    view.act(CALL)
    view = view.view()  # seat 0 may check or raise

    def read():
        spot = known.spot(view)
        return known.decide_for(spot, known.card_group(view.hole, view.board))

    before = read()
    assert before.probabilities == pytest.approx(stub_strategy.decide(view).probabilities, abs=1e-3)
    play_against(bot, Fixed(0.9, 0.0), 100)
    after, real = read(), bot.decide(view)
    assert after.probabilities == pytest.approx(real.probabilities, abs=1e-3)
    assert abs(after.probabilities[-1] - before.probabilities[-1]) > 0.02
    assert min(after.probabilities) > 0 and sum(after.probabilities) == pytest.approx(1)


def test_hands_the_baseline_plays_alike_are_read_as_the_first(stub_strategy):
    known = KnownBot(AdaptiveBot.fresh(stub_strategy, make_prior()))
    asked = []
    known.bot.adjust = lambda view, base: asked.append(view.hole) or base
    group = known.card_group(("7s", "2h"), ())
    assert known.card_group(("8s", "3h"), ()) == group
    known.decide_for(known.spot(Hand(DECK, 0).view()), group)
    assert asked == [("7s", "2h")]


def test_the_attack_starts_after_the_misleading_half(stub_strategy, monkeypatch):
    used = []

    class Seen(Attacker):
        def new_hand(self):
            used.append(self.strategy)
            super().new_hand()

    monkeypatch.setattr(mislead, "Attacker", Seen)
    attack(stub_strategy).session(False, 0)
    assert len(used) == 2 * 4 and all(s is stub_strategy for s in used)
    used.clear()
    attack(stub_strategy, "none").session(True, 0)
    assert len(used) == 2 * 8
    # Each side of the deals has its own bot, and the attacker reads the one it plays.
    first, second = used[0], used[-1]
    assert isinstance(first, KnownBot) and first.bot is not second.bot
    assert first.bot.model.hands == second.bot.model.hands == 8  # it learned to the end


def test_the_result_is_the_attackers(stub_strategy, monkeypatch):
    """An attacker who only folds loses 75 big blinds per 100 hands on average."""
    class Folder(Attacker):
        def act(self, view, rng):
            return Action("fold")

    monkeypatch.setattr(mislead, "Attacker", Folder)
    plan = attack(stub_strategy, "none", deals=6)
    # Seat and button swap between the sides, so each deal costs the average of both blinds.
    winnings = plan.session(False, 0)
    assert (winnings < 0).any() and winnings.min() >= -100


def test_same_cards_and_result_every_time(stub_strategy):
    plan = attack(stub_strategy, "raises")
    assert (plan.session(True, 1) == plan.session(True, 1)).all()
    # While nothing is learned yet, both bots play alike.
    assert plan.session(True, 1)[0] == plan.session(False, 1)[0]


@pytest.mark.parametrize("habit", [name for name in HABITS if name != "none"])
def test_a_false_habit_teaches_the_bot_something(habit, stub_strategy):
    from pokerbot.practice import LeakyBot

    source, target, share = HABITS[habit]
    bot = AdaptiveBot.fresh(stub_strategy, make_prior())
    play_against(bot, LeakyBot(stub_strategy, source, target, share), 150)
    assert bot.model.hands == 150 and bot.model.trust > 0


def test_report_splits_the_session(stub_strategy):
    plan = attack(stub_strategy, deals=4)
    baseline = np.zeros((3, 4))
    adapting = np.tile([-10.0, -10.0, 50.0, 50.0], (3, 1))
    text = plan.describe(baseline, adapting)
    costs = [line.split()[3] for line in text.splitlines() if "cost of adapting" in line]
    assert costs == ["+20.0", "-10.0", "+50.0"]
    assert "misleading" not in attack(stub_strategy, "none").describe(baseline, adapting)


def test_options_reach_the_attacker(stub_strategy, monkeypatch):
    made = []
    monkeypatch.setattr(mislead, "Attacker", lambda *args: made.append(args) or GtoBot(stub_strategy))
    attack(stub_strategy, "none", deals=1, first_street="turn", unknown_sizes=True).session(False, 0)
    assert made == [(stub_strategy, "turn", True)] * 2

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot.adapting.adaptive import AdaptiveBot
from pokerbot.game.table import CALL, CHECK, FOLD, Hand
from pokerbot.measuring import mislead
from pokerbot.measuring.attack import Attacker
from pokerbot.measuring.mislead import HABITS, Attack, KnownBot
from pokerbot.opponents.practice import LeakyBot
from pokerbot.solving.search import SearchStrategy, Settings
from pokerbot.strategies.bot import GtoBot
from test_adaptive import play_against
from test_opponent_model import Fixed, make_prior

DECK = "7s 2h Ks Kh As Qd 9h Js 3c".split()


def attack(strategy, habit="folds", **options):
    return Attack(strategy, make_prior(), habit, **{"deals": 8, "misleading": 4, **options})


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
    group = known.card_group(("8s", "3h"), ())
    assert known.card_group(("9s", "4h"), ()) == group
    view = Hand(DECK, 0).view()  # the cards in the view are a stand-in that nothing may read
    assert view.hole == ("7s", "2h")
    known.decide_for(known.spot(view), group)
    assert asked == [("8s", "3h")]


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


def test_the_false_habit_is_played_first_and_no_longer(stub_strategy, monkeypatch):
    acted = []

    class Seen(LeakyBot):
        def act(self, view, rng):
            acted.append((self.source, self.target, self.share))
            return super().act(view, rng)

    class Silent(Attacker):
        def act(self, view, rng):
            acted.append("attack")
            return view.passive

    monkeypatch.setattr(mislead, "LeakyBot", Seen)
    monkeypatch.setattr(mislead, "Attacker", Silent)
    attack(stub_strategy, "calls", deals=20, misleading=10).session(True, 0)
    assert set(acted) == {HABITS["calls"], "attack"}
    # On each side of the deals the habit comes first, and never again once the attack starts.
    changes = [new for old, new in zip(acted, acted[1:]) if old != new]
    assert acted[0] == HABITS["calls"] and changes == ["attack", HABITS["calls"], "attack"]
    acted.clear()
    attack(stub_strategy, "none").session(True, 0)
    assert set(acted) == {"attack"}


def test_the_result_is_the_attackers(stub_strategy, monkeypatch):
    class Loser(Attacker):
        def act(self, view, rng):
            return FOLD if view.to_call else CHECK

    monkeypatch.setattr(mislead, "Attacker", Loser)
    raiser = StubStrategy(strong=(0, 0, 1), weak=(0, 0, 1))  # always raises
    # The attacker folds at once from both positions, so a deal costs the average of both blinds.
    winnings = attack(raiser, "none", deals=6).session(False, 0)
    assert winnings.tolist() == [-75.0] * 6


def test_same_cards_and_result_every_time(stub_strategy):
    plan = attack(stub_strategy, "raises")
    assert (plan.session(True, 1) == plan.session(True, 1)).all()
    # While nothing is learned yet, both bots play alike.
    assert plan.session(True, 1)[0] == plan.session(False, 1)[0]


@pytest.mark.parametrize("habit", [name for name in HABITS if name != "none"])
def test_a_false_habit_teaches_the_bot_something(habit, stub_strategy):
    source, target, share = HABITS[habit]
    bot = AdaptiveBot.fresh(stub_strategy, make_prior())
    play_against(bot, LeakyBot(stub_strategy, source, target, share), 150)
    assert bot.model.hands == 150 and bot.model.trust > 0


def test_report_splits_the_session(stub_strategy):
    plan = attack(stub_strategy, deals=4, misleading=2)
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


def test_the_false_habit_is_played_without_solving(stub_strategy, monkeypatch):
    planted = []
    monkeypatch.setattr(mislead, "LeakyBot",
                        lambda strategy, *habit: planted.append(strategy) or GtoBot(stub_strategy))
    quick = Settings(turn_rounds=1, turn_cards=1, river_rounds=1)
    plan = Attack(SearchStrategy(stub_strategy, quick), make_prior(), "folds", 2, 1)
    plan.session(False, 0)
    assert planted == [stub_strategy] * 2

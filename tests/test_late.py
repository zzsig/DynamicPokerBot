"""The comparison of ways to play the turn and river."""

import copy
import json
from dataclasses import replace
from random import Random

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot import late, weak
from pokerbot.adaptive import AdaptSettings
from pokerbot.boards import combo_index
from pokerbot.cards import COMBOS
from pokerbot.opponent_model import LOOSENESS, OpponentModel, Prior
from pokerbot.opponents import GtoBot
from pokerbot.practice import SOLVED, LeakyBot, PickyLeakyBot
from pokerbot.search import Settings
from pokerbot.solver import Sizes
from pokerbot.table import CALL, CHECK, FOLD, STACK, Action, Hand

QUICK = Settings(turn=Sizes((1.0,), (), 1), river_on_turn=Sizes((), (), 0),
                 river=Sizes((1.0,), (), 1), turn_rounds=8, turn_cards=12, river_rounds=20)
CARDS = ("Ac", "Kc", "7d", "7s", "Ah", "9c", "4d", "2h", "Js")


@pytest.fixture
def prior():
    return Prior({"turn bet large": (0.4, 0.4, 0.2)}, np.zeros((len(LOOSENESS),) * 2))


def play(*actions, button=0, stack=STACK):
    hand = Hand(CARDS, button, stack)
    for action in actions:
        hand.act(action)
    return hand


TO_TURN = (Action("raise", 300), CALL, CHECK, CHECK)


# A leak that depends on the hand.

def test_a_picky_leak_only_changes_the_hands_it_picks():
    bot = PickyLeakyBot(StubStrategy(), "passive", "fold", 1.0, low=0.2, high=0.5)
    hand = play(*TO_TURN, Action("raise", 600))
    strategy = StubStrategy()
    assert not bot.picks(("As", "Ad"), hand.board) and not bot.picks(("6c", "3c"), hand.board)
    strengths = {i: bot.picks(COMBOS[i], hand.board) for i in range(len(COMBOS))}
    assert 0.25 < np.mean(list(strengths.values())) < 0.32  # of all hands, 6% hold a board card
    for i in range(0, len(COMBOS), 97):
        view = replace(hand.view(), hole=COMBOS[i])
        plain, played = strategy.decide(view), bot.decide(view)
        if strengths[i]:
            assert played.probability(CALL) == 0
            assert played.probability(FOLD) == pytest.approx(
                plain.probability(FOLD) + plain.probability(CALL))
        else:
            assert played == plain


@pytest.mark.parametrize("name", [*SOLVED, "itself"])
def test_the_opponents_are_known_exactly(name):
    """What the observer thinks the opponent does is what they do."""
    bot = late.PRACTICE[name](StubStrategy(), 0)
    known = late.KnownStrategy(bot)
    rng = Random(5)
    for number in range(4):
        hand = Hand.deal(rng, number % 2)
        while not hand.finished:
            view = hand.view()
            real = bot.decide(view) if isinstance(bot, LeakyBot) else bot.strategy.decide(view)
            assert known.decide_for(known.spot(view),
                                    known.card_group(view.hole, view.board)) == real
            hand.act(rng.choice([a for a in real.actions if a != FOLD]))


# Playing on.

@pytest.mark.parametrize("stack", [STACK, 3000])
def test_the_opponent_gets_cards_that_fit_their_betting(stack):
    # This opponent raises with strong hands only.
    bot = GtoBot(StubStrategy(strong=(0, 0, 1), weak=(0.5, 0.5, 0)))
    observer = late.Observer(late.KnownStrategy(bot))
    hand = play(Action("raise", 300), CALL, CHECK, button=1, stack=stack)  # seat 1 raises
    hand.act(Action("raise", 600))  # seat 1 bets the flop
    hand.act(CALL)
    asked, spot = set(), bot.strategy.spot
    bot.strategy.spot = lambda view: asked.add(view.stack) or spot(view)
    hero = StubStrategy(strong=(0, 1, 0), weak=(1, 0, 0))  # calls with strong hands only
    observer.watch(hand, hero)
    assert asked == {stack}
    rng = Random(1)
    rivers, ours = set(), set()
    for _ in range(50):
        deal = observer.another_deal(hand, rng)
        assert deal.board == hand.board
        assert deal.history == hand.history and deal.actor == hand.actor
        assert deal.view().stack == stack
        assert all(StubStrategy().card_group(hole, ()) for hole in deal.holes)
        assert not observer.weights[combo_index(deal.holes[0])]
        ours.add(deal.holes[0])
        rivers.add(deal.runout[4])
        assert len({*deal.holes[0], *deal.holes[1], *deal.runout}) == 9
    assert len(rivers) > 20 and len(ours) > 20


def watched(hand, ours=None):
    observer = late.Observer(late.KnownStrategy(GtoBot(StubStrategy())))
    observer.watch(hand, StubStrategy())
    if ours:
        observer.ours[:] = 0
        observer.ours[combo_index(ours)] = 1
    return observer


def test_the_bots_cards_are_as_likely_as_its_betting_makes_them():
    observer = watched(play(*TO_TURN))  # it raised before the flop and checked after it
    strong, weak = (observer.ours[combo_index(hole)] for hole in (("Qd", "Qs"), ("3c", "8d")))
    assert strong == pytest.approx(0.5 * 0.5) and weak == pytest.approx(0.1 * 0.9)
    assert observer.ours[combo_index(("Ah", "Kd"))] == 0  # on the board


def test_likelier_cards_come_more_often():
    hand = play(*TO_TURN)
    observer = watched(hand, ("Ac", "Kc"))
    often, seldom = (combo_index(hole) for hole in (("Qd", "Qs"), ("3c", "8d")))
    observer.theirs[:] = 0
    observer.theirs[[often, seldom]] = 9, 1
    observer.theirs[combo_index(("Ac", "Ad"))] = 9  # impossible against this hand
    rng = Random(2)
    drawn = [observer.another_deal(hand, rng).holes[1] for _ in range(400)]
    assert drawn.count(COMBOS[often]) / 400 == pytest.approx(0.9, abs=0.05)
    assert set(drawn) == {COMBOS[often], COMBOS[seldom]}


def test_a_showdown_counts_as_the_average_over_the_opponents_hands():
    class Checks:
        def act(self, view, rng):
            return view.passive

    hand = play(*TO_TURN)
    observer = watched(hand, ("Ac", "Kc"))
    deal = observer.another_deal(hand, Random(3))
    before = observer.weights.copy()
    results = {observer.finish(copy.deepcopy(deal), Checks(), Checks(), (Random(1), Random(2)))
               for _ in range(2)}
    assert (observer.weights == before).all()  # ready to be used again
    (result,) = results
    # Pair of aces with the king: usually ahead of the seat 1 range, for 300 chips.
    assert 100 < result < 300
    assert result != round(result)


def test_a_fold_counts_as_the_chips_lost():
    class Folds:
        def act(self, view, rng):
            return FOLD if view.to_call else view.passive

    class Bets:
        def act(self, view, rng):
            return view.raise_to(600) if view.can_raise else view.passive

    observer = watched(play(*TO_TURN))
    rngs = Random(1), Random(2)
    for bot, opponent, result in ((Folds(), Bets(), -300), (Bets(), Folds(), 300)):
        deal = observer.another_deal(play(*TO_TURN), Random(1))
        assert observer.finish(deal, bot, opponent, rngs) == result


def session(prior, players=late.PLAYERS, **options):
    options = {"learn": 3, "deals": 8, "repeats": 2, "seed": 1, "index": 0, **options}
    return late.play_session(StubStrategy(), prior, lambda: LeakyBot(
        StubStrategy(), "passive", "fold", 0.3), players=players, solving=QUICK, **options)


def test_sessions_repeat_exactly_and_players_do_not_affect_each_other(prior):
    results = session(prior)
    assert results.shape == (3, 8)
    assert (session(prior) == results).all()
    assert (session(prior, players=("both", "adapting")) == results[[2, 0]]).all()
    assert (session(prior, index=1) != results).any()
    reached = (results != 0).any(axis=0)
    assert 0 < reached.sum() < 8  # hands that end before the turn count as no difference


def test_one_in_so_many_deals_is_measured_from_both_positions(prior, monkeypatch):
    seen = []
    watch = late.Observer.watch
    monkeypatch.setattr(late.Observer, "watch", lambda self, hand, bot: (
        seen.append((bot.model.hands, hand.button)), watch(self, hand, bot)))
    assert session(prior, learn=2, deals=41, every=4, repeats=1).shape == (3, 10)
    assert {(hands - 2) % 4 for hands, _ in seen} == {0} and max(seen)[0] < 42
    assert {button for _, button in seen} == {0, 1}


def test_weak_people_can_be_the_opponent(prior):
    results = late.play_session(
        StubStrategy(), prior, lambda: weak.PRACTICE["station"].meet("a"), 2, 6, 1, 1, 0,
        late.ALL_PLAYERS, solving=QUICK)
    assert results.shape == (5, 6) and (results != 0).any()


def test_every_player_is_what_its_name_says(prior):
    model, settings = OpponentModel(prior), AdaptSettings(cap=0.5)
    players = late.make_players(StubStrategy(), model, settings, QUICK)
    assert set(players) == set(late.ALL_PLAYERS)
    assert type(players["adapting"].strategy) is StubStrategy
    for name in ("adapting", "adapting-solved"):
        assert players[name].model is model and players[name].settings == settings
    for name in ("solving", "adapting-solved"):
        assert type(players[name].strategy) is late.SearchStrategy
    for name, bigger in (("both", True), ("small-bets", False)):
        strategy = players[name].strategy
        assert strategy.bigger_bets == bigger
        assert strategy.reading.model is model and strategy.reading.settings == settings


def test_a_whole_set_of_people_can_be_played(prior, monkeypatch, tmp_path):
    monkeypatch.setattr(late, "make_strategy", lambda args: StubStrategy())
    monkeypatch.setattr(late, "load_prior", lambda strategy, label: prior)
    met = []

    def play_session(strategy, prior, meet, learn, deals, *rest, every):
        met.append(meet())
        return np.ones((2, deals // every))

    monkeypatch.setattr(late, "play_session", play_session)
    path = tmp_path / "set.json"
    common = ["late", "--sessions", "2", "--deals", "6", "--workers", "1"]
    monkeypatch.setattr("sys.argv", [*common, "--set", "practice", "--every", "3", "--players",
                                     "both", "small-bets", "--save", str(path)])
    late.main()
    assert len({person.habits for person in met}) == 2 * len(weak.PRACTICE)
    saved = json.loads(path.read_text())
    assert saved["every"] == 3 and list(saved["chips_by_session_and_deal"]) == list(weak.PRACTICE)
    for wrong in (["--set", "final", "--attack"], ["--set", "final", "--opponent", "nit"],
                  ["--opponent", "nit", "--every", "0"], ["--opponent", "nit", "--every", "7"]):
        monkeypatch.setattr("sys.argv", [*common, *wrong])
        with pytest.raises(SystemExit):
            late.main()


def test_only_deals_after_learning_are_measured(prior, monkeypatch):
    trusts = []
    forget = late.ExploitStrategy.forget
    monkeypatch.setattr(late.ExploitStrategy, "forget", lambda self: (
        trusts.append(self.reading.model.hands), forget(self)))
    session(prior, learn=5, deals=10)
    assert trusts and min(trusts) >= 5 and trusts == sorted(set(trusts))


def test_the_report_averages_over_opponents_but_not_itself():
    ones = np.ones((3, 4))
    results = {name: {"adapting": 0 * ones, "solving": 1 * ones, "both": value * ones}
               for name, value in (("a", 2), ("b", 4), ("itself", 100))}
    text = late.report(results)
    assert "average of 2, both over adapting: +3.0 ± 0.0 bb/100" in text
    assert "average of 2, both over solving: +2.0 ± 0.0 bb/100" in text
    assert "itself\n  both over adapting: +100.0" in text


def test_the_command_saves_every_deal(prior, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(late, "make_strategy", lambda args: StubStrategy())
    monkeypatch.setattr(late, "load_prior", lambda strategy, label: prior)
    path = tmp_path / "new" / "late.json"
    monkeypatch.setattr("sys.argv", [
        "late", "--opponent", "leaky-folds-third", "--opponent", "itself", "--players",
        "adapting", "--sessions", "2", "--learn", "1", "--deals", "3", "--repeats", "1",
        "--workers", "1", "--save", str(path)])
    late.main()
    saved = json.loads(path.read_text())
    assert np.shape(saved["chips_by_session_and_deal"]["itself"]["adapting"]) == (2, 3)
    assert "itself" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["late", "--opponent", "itself", "--sessions", "1"])
    with pytest.raises(SystemExit):
        late.main()


# The worst case.

def test_the_attacker_faces_a_misled_bot_and_plain_solving(prior, monkeypatch):
    seen = []

    class Watched(late.Attacker):
        def __init__(self, strategy, street):
            super().__init__(strategy, street)
            seen.append((strategy, street))

    monkeypatch.setattr(late, "Attacker", Watched)
    results = late.attack_session(StubStrategy(), prior, "folds", 20, 3, 1, 0, solving=QUICK)
    assert results.shape == (2, 3) and np.isfinite(results).all()
    assert {street for _, street in seen} == {"turn"}
    plain, misled = seen[0][0], seen[-1][0]
    assert type(plain) is late.SearchStrategy and type(misled) is late.ExploitStrategy
    assert misled.reading.model.hands == 20  # it learned, and then stopped
    again = late.attack_session(StubStrategy(), prior, "folds", 20, 3, 1, 1, solving=QUICK)
    assert (again != results).any()


def test_every_session_attacks_new_hands(prior, monkeypatch):
    played = []
    monkeypatch.setattr(late, "attack_hand", lambda attacker, seed, number: (
        played.append((type(attacker.strategy).__name__, number)), 0.0)[1])
    for index in range(3):
        late.attack_session(StubStrategy(), prior, "folds", 1, 4, 1, index, solving=QUICK)
    for target in ("SearchStrategy", "ExploitStrategy"):
        assert [number for name, number in played if name == target] == list(range(12))


def test_the_attack_report_shows_the_cost():
    results = {name: {"solving": np.ones((2, 3)), "both": np.full((2, 3), value)}
               for name, value in (("folds", 3.0), ("calls", 5.0))}
    text = late.attack_report(results)
    assert "false habit: calls\n  wins from solving: +1.0" in text
    assert "cost of using habits: +2.0" in text and "average cost: +3.0" in text


def test_the_attack_command(prior, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(late, "make_strategy", lambda args: StubStrategy())
    monkeypatch.setattr(late, "load_prior", lambda strategy, label: prior)
    monkeypatch.setattr(late, "attack_session", lambda *args: np.ones((2, args[4])))
    monkeypatch.setattr("sys.argv", ["late", "--attack", "--sessions", "2", "--deals", "4",
                                     "--workers", "1", "--save", str(tmp_path / "a.json")])
    late.main()
    assert "average cost: +0.0" in capsys.readouterr().out
    saved = json.loads((tmp_path / "a.json").read_text())["chips_by_session_and_deal"]
    assert list(saved) == ["folds", "calls", "raises"]
    assert np.shape(saved["folds"]["both"]) == (2, 4)
    monkeypatch.setattr("sys.argv", ["late"])
    with pytest.raises(SystemExit):
        late.main()

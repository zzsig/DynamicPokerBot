"""The comparison from the turn on, with nearly all luck taken out."""

import copy
import json
from dataclasses import replace
from random import Random

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot import turns, weak
from pokerbot.adaptive import AdaptiveBot
from pokerbot.cards import COMBOS, DECK
from pokerbot.exploit import ExploitStrategy
from pokerbot.opponent_model import LOOSENESS, OpponentModel, Prior
from pokerbot.search import SearchStrategy, Settings
from pokerbot.solver import Sizes
from pokerbot.table import CALL, CHECK, FOLD, Action, Hand

QUICK = Settings(turn=Sizes((1.0,), (), 1), river_on_turn=Sizes((), (), 0),
                 river=Sizes((1.0,), (), 1), turn_rounds=8, turn_cards=12, river_rounds=20)
CARDS = ("Ac", "Kc", "7d", "7s", "Ah", "9c", "4d", "2h", "Js")
TURN = CARDS[4:8]
MANIAC = weak.PRACTICE["maniac"].meet("somebody")
TO_TURN = (Action("raise", 300), CALL, CHECK, CHECK)
# What this person raises to on the button.
OPENS = next(action for action in MANIAC.decide(Hand(CARDS, 1).view()).actions
             if action.kind == "raise")


@pytest.fixture
def prior():
    return Prior({"turn bet large": (0.4, 0.4, 0.2)}, np.zeros((len(LOOSENESS),) * 2))


def play(*actions, button=0):
    hand = Hand(CARDS, button)
    for action in actions:
        hand.act(action)
    return hand


def to_turn(button=0):
    return play(OPENS if button else TO_TURN[0], *TO_TURN[1:], button=button)


def make_spot(name="a", person=MANIAC, button=0):
    return turns.Spot(to_turn(button), StubStrategy(), weak.KnownPerson(person), Random(name))


class Always:
    """Checks or folds, unless it is told to bet or call."""

    def __init__(self, bets=0, calls=False):
        self.bets, self.calls = bets, calls

    def decide(self, view):
        action = view.passive if self.calls or not view.to_call else FOLD
        if self.bets and view.can_raise and not view.to_call:
            action = view.raise_to(self.bets)
        return turns_decision({action: 1.0})


def turns_decision(chances):
    return weak.Decision(tuple(chances), tuple(chances.values()), "test")


class Passive(weak.Person):
    """Never bets, and calls or folds everything."""

    def __init__(self, calls):
        super().__init__()
        self.calls = calls

    def decide(self, view):
        if view.street in ("preflop", "flop"):
            return super().decide(view)
        return turns_decision({view.passive if self.calls or not view.to_call else FOLD: 1.0})


# The hands that both players can have.

@pytest.mark.parametrize("button", [0, 1])
def test_hands_are_as_likely_as_the_betting_makes_them(button):
    spot = make_spot(button=button)
    hand = to_turn(button)
    past = [(view, action) for view, action in turns.views(button, hand.stack, tuple(hand.history))
            if view.seat == 1]
    assert len(past) == 2
    for i in range(0, len(COMBOS), 41):
        expected = np.prod([MANIAC.decide(replace(view, hole=COMBOS[i])).probability(action)
                            for view, action in past])
        if set(COMBOS[i]) & set(TURN):
            expected = 0
        assert spot.theirs[i] == pytest.approx(expected)
    assert not any(set(hole) & set(TURN) for hole in spot.holes)
    assert spot.ours @ spot.apart @ spot.theirs == pytest.approx(1)
    assert spot.hand.board == TURN and spot.hand.history == hand.history


def test_the_bots_likelier_hands_come_more_often(monkeypatch):
    monkeypatch.setattr(turns, "HOLES", 4000)
    strategy, spot = StubStrategy(), make_spot()
    strong = [strategy.card_group(hole, ()) for hole in spot.holes]
    every = [hole for hole in COMBOS if not set(hole) & set(TURN)]
    # It opened with these hands and checked the flop with them, each with its own chance.
    chances = {True: 0.5 * 0.5, False: 0.1 * 0.9}
    weights = np.array([chances[strategy.card_group(hole, ())] for hole in every])
    groups = np.array([strategy.card_group(hole, ()) for hole in every])
    # The person's cards matter a little too, so this is not exact.
    assert np.mean(strong) == pytest.approx(weights[groups].sum() / weights.sum(), abs=0.04)


def test_every_river_comes():
    rivers = {make_spot(str(i)).hand.runout[4] for i in range(60)}
    assert len(rivers) > 25 and not rivers & set(TURN)


# Following the betting.

def test_folds_and_showdowns_count_their_chips():
    spot = make_spot(person=Passive(calls=False))
    assert spot.value(Always(bets=700).decide) == pytest.approx(300)
    checked = spot.value(Always().decide)
    assert -300 < checked < 300
    # Twice the chips, so twice the result, on the same river card.
    spot = make_spot(person=Passive(calls=True))
    checked = spot.value(Always().decide)

    class BetsTheTurn(Always):
        def decide(self, view):
            return turns_decision({view.raise_to(300) if view.street == "turn"
                                   and view.can_raise else view.passive: 1.0})

    assert spot.value(BetsTheTurn().decide) == pytest.approx(2 * checked)


def test_all_in_on_the_turn_counts_every_river():
    values = []
    for name in ("a", "b", "c"):
        spot = make_spot(person=Passive(calls=True))
        river = Random(name).choice([card for card in DECK if card not in TURN])
        cards = [card for card in DECK if card not in (*TURN, river)][:4]
        spot.hand = Hand([*cards, *TURN, river], 0)
        for action in TO_TURN:
            spot.hand.act(action)
        values.append(spot.value(Always(bets=99_999).decide))
    assert values[0] == pytest.approx(values[1]) and values[0] == pytest.approx(values[2])


def test_the_value_is_the_average_of_hands_that_are_played_out():
    """Many spots with their own river cards, against as many hands with real cards."""
    bot, names = StubStrategy(), range(150)
    spots = [make_spot(f"value-{i}") for i in names]
    worked_out = [spot.value(bot.decide) for spot in spots]
    rng, played = Random(4), []
    for spot in spots:
        for i, weight in zip(range(40), spot.ours):
            fits = spot.theirs * spot.apart[i]
            # Every one of the bot's hands stands for as many real hands as the others.
            assert weight * fits.sum() == pytest.approx(1 / 40)
        for _ in range(160):
            i = rng.randrange(40)
            theirs = COMBOS[rng.choices(range(len(COMBOS)), spot.theirs * spot.apart[i])[0]]
            known = (*spot.holes[i], *theirs, *TURN)
            river = rng.choice([card for card in DECK if card not in known])
            hand = Hand([*known, river], 0)
            for action in TO_TURN:
                hand.act(action)
            while not hand.finished:
                view = hand.view()
                hand.act((bot, MANIAC)[view.seat].decide(view).pick(rng))
            played.append(hand.winnings()[0])
    margin = 3 * np.hypot(np.std(played) / len(played) ** 0.5,
                          np.std(worked_out) / len(worked_out) ** 0.5)
    assert margin < 70
    assert np.mean(worked_out) == pytest.approx(np.mean(played), abs=margin)


def test_leaving_out_unlikely_lines_changes_nothing_on_average(monkeypatch):
    bot, spot = StubStrategy(), make_spot()
    monkeypatch.setattr(turns, "LEAST", 0.2)
    rough = []
    for i in range(400):
        again = copy.copy(spot)
        again.name = str(i)
        rough.append(again.value(bot.decide))
    # The person's sizes are drawn too, so the exact value needs an average as well.
    monkeypatch.setattr(turns, "LEAST", 1e-9)
    exact = []
    for i in range(30):
        again = copy.copy(spot)
        again.name = f"exact-{i}"
        exact.append(again.value(bot.decide))
    margin = 3 * np.hypot(np.std(rough) / 20, np.std(exact) / 30 ** 0.5)
    assert np.std(rough) > np.std(exact) and margin < 100
    assert np.mean(rough) == pytest.approx(np.mean(exact), abs=margin)


def test_the_same_spot_gives_the_same_value():
    spot, bot = make_spot(), StubStrategy()
    assert spot.value(bot.decide) == spot.value(bot.decide)
    assert spot.value(bot.decide) == make_spot().value(bot.decide)


# Whole measurements.

def test_every_player_is_what_its_name_says(prior):
    model, strategy = OpponentModel(prior), StubStrategy()
    players = turns.make_players(strategy, model, QUICK)
    assert tuple(players) == turns.PLAYERS
    for name in ("adapting", "adapting-solved"):
        assert type(players[name]) is AdaptiveBot
        assert players[name].model is model and not players[name].learning
    assert players["adapting"].strategy is strategy
    for solved in (players["solving"], players["adapting-solved"].strategy):
        assert type(solved) is SearchStrategy and solved.settings == QUICK
    for name, bigger in (("both", True), ("small-bets", False)):
        assert type(players[name]) is ExploitStrategy
        assert players[name].bigger_bets == bigger and players[name].reading.model is model
        assert players[name].settings == QUICK


def test_a_spot_meets_a_bot_that_has_learned_some_hands(prior, monkeypatch):
    seen, make = [], turns.make_players

    def watch(strategy, model, solving):
        seen.append(model.hands)
        return make(strategy, model, solving)

    class Quick:
        def __init__(self, *args):
            pass

        def value(self, decide):
            return 1.0

    monkeypatch.setattr(turns, "Spot", Quick)
    monkeypatch.setattr(turns, "make_players", watch)
    for i in range(12):
        values = turns.play_spot(StubStrategy(), prior, MANIAC, ("adapting",), 5, str(i), QUICK)
        assert np.isfinite(values).all()
    assert set(seen) <= set(range(6)) and len(set(seen)) > 3


def test_hands_that_end_early_count_as_nothing(prior, monkeypatch):
    monkeypatch.setattr(turns.Spot, "value", lambda self, decide: 1000.0)
    values = [turns.play_spot(StubStrategy(), prior, MANIAC, ("adapting",), 0, str(i), QUICK)[0]
              for i in range(10)]
    shares = np.array(values) / 1000 * turns.TRIES
    assert shares == pytest.approx(shares.round()) and 0 < shares.mean() < turns.TRIES
    never = StubStrategy(strong=(1, 0, 0), weak=(1, 0, 0))
    monkeypatch.setattr(weak.Person, "act", lambda self, view, rng: FOLD if view.to_call
                        else view.raise_to(view.max_raise_to))
    assert (turns.play_spot(never, prior, MANIAC, ("adapting", "solving"), 0, "a", QUICK)
            == 0).all()


def test_players_do_not_affect_each_other(prior):
    def values(*players):
        return turns.play_spot(StubStrategy(), prior, MANIAC, players, 3, "b", QUICK)

    first = values("adapting-solved", "both", "solving")
    assert (values("both", "adapting-solved") == first[[1, 0]]).all()


def test_the_report():
    results = {"a": {"solving": np.array([1.0, 1.0]), "both": np.array([3.0, 3.0])},
               "b": {"solving": np.array([1.0, 1.0]), "both": np.array([5.0, 5.0])}}
    text = turns.report(results, ["solving"])
    assert "average of 2\n  solving: +1.0" in text
    assert "both over solving: +3.0 ± 0.0" in text.split("average of 2")[1]
    assert "both over solving: +2.0" in text.split("b\n")[0]
    assert "solving over solving" not in text and "solving over both" not in text


def test_the_command_saves_every_spot(prior, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(turns, "make_strategy", lambda args: StubStrategy())
    monkeypatch.setattr(turns, "load_prior", lambda strategy, label: prior)
    met = []

    def play_spot(strategy, prior, person, players, hands, name):
        met.append(person.habits)
        assert hands == 50
        return np.arange(len(players), dtype=float)

    monkeypatch.setattr(turns, "play_spot", play_spot)
    path = tmp_path / "new" / "turns.json"
    common = ["turns", "--workers", "1", "--players", "solving", "both", "--over", "solving"]
    monkeypatch.setattr("sys.argv", [*common, "--spots", "3", "--hands", "50", "--seed", "9",
                                     "--save", str(path)])
    turns.main()
    assert len(set(met)) == 3 * len(weak.PRACTICE)
    saved = json.loads(path.read_text())
    assert saved["seed"] == 9 and saved["hands"] == 50 and saved["set"] == "practice"
    assert list(saved["chips_by_spot"]) == list(weak.PRACTICE)
    assert saved["chips_by_spot"]["nit"] == {"solving": [0.0] * 3, "both": [1.0] * 3}
    assert "both over solving: +1.0 ± 0.0" in capsys.readouterr().out
    for wrong in (["--spots", "1"], ["--hands", "-1"], ["--over", "adapting"]):
        monkeypatch.setattr("sys.argv", [*common, *wrong])
        with pytest.raises(SystemExit):
            turns.main()



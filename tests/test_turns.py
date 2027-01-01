"""The comparison from the turn on, with nearly all luck taken out."""

import copy
import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from random import Random

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot.adapting.adaptive import AdaptiveBot
from pokerbot.adapting.exploit import ExploitingBot
from pokerbot.adapting.opponent_model import OpponentModel
from pokerbot.adapting.rates import LOOSENESS, Prior
from pokerbot.game.cards import COMBOS, DECK, compare
from pokerbot.game.table import CALL, CHECK, FOLD, STACK, Action, Hand, PlayerActed
from pokerbot.measuring import turns
from pokerbot.opponents import weak
from pokerbot.solving.betting import Sizes
from pokerbot.solving.search import SearchStrategy, Settings
from pokerbot.strategies.stacks import AnyStack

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


def make_flop_spot(name="a", person=MANIAC):
    return turns.Spot(play(*TO_TURN[:2]), StubStrategy(), weak.KnownPerson(person), Random(name))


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


class BetsTheRiver(Always):
    def decide(self, view):
        bets = view.street == "river" and view.can_raise and not view.to_call
        return turns_decision({view.raise_to(500) if bets else view.passive: 1.0})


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


def count_showdowns(spot):
    """What each pair of hands wins on average over the rivers it can see, worked out plainly."""
    total = np.zeros((len(spot.holes), len(COMBOS)))
    for card in DECK:
        if card in TURN:
            continue
        live = [i for i, hole in enumerate(COMBOS) if not set(hole) & {*TURN, card}]
        values = dict(zip(live, turns.hand_values((*TURN, card), live)))
        for row, hole in enumerate(spot.holes):
            if card not in hole:
                mine = values[COMBOS.index(hole)]
                total[row, live] += [np.sign(mine - values[i]) for i in live]
    for row, hole in enumerate(spot.holes):
        total[row, [bool(set(hole) & set(other)) for other in COMBOS]] = 0
    return total / 44


def test_showdowns_over_all_rivers_match_a_plain_count():
    spot = make_spot(person=Passive(calls=True))
    share = spot.ours @ count_showdowns(spot) @ spot.theirs
    assert spot.value(Always(bets=99_999).decide) == pytest.approx(10_000 * share)
    checked, folded = [], []
    for card in DECK:
        if card not in TURN:
            again = make_spot(person=Passive(calls=True))
            spare = [other for other in DECK if other not in (*TURN, card)][:4]
            again.hand = Hand([*spare, *TURN, card], 0)
            for action in TO_TURN:
                again.hand.act(action)
            checked.append(again.value(Always().decide))
            again.person = turns.KnownPlayer(weak.KnownPerson(Passive(calls=False)))
            folded.append(again.value(BetsTheRiver().decide))
    # A fold on the river also needs the hands that hold the river card to be gone.
    assert np.std(folded) > 1 and np.mean(folded) == pytest.approx(300)
    assert np.std(checked) > 5
    assert np.mean(checked) == pytest.approx(300 * share)


def test_one_size_stands_for_all_in_the_long_run():
    spot = make_spot()
    hand = to_turn()
    table = spot.person.table(hand.view(), spot.theirs)
    raises = [action for action in table if action.kind == "raise"]
    assert len(raises) == 3
    total, chosen = {action: 0 for action in table}, set()
    for i in range(4000):
        spot.name = str(i)
        kept = spot._one_size(table, spot.theirs, ())
        assert len(kept) == len(table) - 2
        for action, chances in kept.items():
            total[action] = total[action] + chances / 4000
        chosen |= set(kept)
    assert chosen == set(table)
    for action, chances in table.items():
        assert total[action] @ spot.theirs == pytest.approx(chances @ spot.theirs, rel=0.1)


def test_the_two_draws_for_a_line_differ(monkeypatch):
    """With the same number for both, a bet that is seldom followed would always get one size."""
    texts = []

    class Watched(Random):
        def __init__(self, text):
            texts.append(text)
            super().__init__(text)

    spot = make_spot()
    monkeypatch.setattr(turns, "Random", Watched)
    spot.value(StubStrategy().decide)
    assert len(set(texts)) == len(texts) > 10


@pytest.mark.parametrize("make, start", [(make_spot, TO_TURN), (make_flop_spot, TO_TURN[:2])])
def test_the_value_is_the_average_of_hands_that_are_played_out(make, start):
    """Many spots with their own cards to come, against as many hands with real cards."""
    bot, names = StubStrategy(), range(150)
    spots = [make(f"value-{i}") for i in names]
    board = play(*start).board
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
            known = (*spot.holes[i], *theirs, *board)
            unseen = [card for card in DECK if card not in known]
            hand = Hand([*known, *rng.sample(unseen, 5 - len(board))], 0)
            for action in start:
                hand.act(action)
            while not hand.finished:
                view = hand.view()
                hand.act((bot, MANIAC)[view.seat].decide(view).pick(rng))
            played.append(hand.winnings()[0])
    margin = 3 * np.hypot(np.std(played) / len(played) ** 0.5,
                          np.std(worked_out) / len(worked_out) ** 0.5)
    assert margin < 100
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


def test_unlikely_lines_do_not_pile_up_their_weights(monkeypatch):
    """A line stands for those left out once, however many rare steps it has."""
    monkeypatch.setattr(turns, "LEAST", 0.2)
    sizes, follow = [], turns.Spot._follow

    def watch(self, hand, decide, ours, theirs, path):
        pots = sum(hand.contributed) / sum(self.hand.contributed)
        sizes.append(ours @ self.apart @ theirs * pots)
        return follow(self, hand, decide, ours, theirs, path)

    monkeypatch.setattr(turns.Spot, "_follow", watch)
    for name in range(20):
        make_flop_spot(str(name)).value(StubStrategy().decide)
    assert min(sizes) == pytest.approx(0.2) and np.isclose(sizes, 0.2).sum() > 100


def test_every_turn_and_river_comes_after_a_flop():
    turned, rivers = zip(*(make_flop_spot(str(i)).hand.runout[3:] for i in range(60)))
    assert min(len(set(turned)), len(set(rivers))) > 25
    assert not {*turned, *rivers} & set(CARDS[4:7])


@pytest.mark.parametrize("make, cards", [(make_flop_spot, 3), (make_spot, 4)])
def test_the_next_card_keeps_the_total_chance(monkeypatch, make, cards):
    """If nobody bets, every hand gets there, once each possible card has come."""
    monkeypatch.setattr(turns, "LEAST", 1e-12)
    spot, follow, arrived = make(), turns.Spot._follow, []
    spot.person.table = lambda view, theirs: {CHECK: np.ones(len(COMBOS))}

    def watch(self, hand, decide, ours, theirs, path):
        if len(hand.board) == cards + 1 and hand.view().seat == 1:
            arrived.append(ours @ self.apart @ theirs)
            return 0.0
        return follow(self, hand, decide, ours, theirs, path)

    monkeypatch.setattr(turns.Spot, "_follow", watch)
    board, history = spot.hand.runout[:cards], list(spot.hand.history)
    left = [card for card in DECK if card not in board]
    for card in left:
        rest = [other for other in left if other != card]
        spot.hand = Hand([*rest[:4], *board, card, *rest[4:8 - cards]], 0)
        for event in history:
            if isinstance(event, PlayerActed):
                spot.hand.act(event.action)
        spot.value(Always().decide)
    assert len(arrived) == len(left)
    assert np.mean(arrived) == pytest.approx(1)


def test_all_in_on_the_flop_counts_many_turns_and_rivers(monkeypatch):
    monkeypatch.setattr(turns, "RUNOUTS", 1000)
    spot = make_flop_spot(person=Passive(calls=True))
    mine, theirs, flop = ("Kd", "Ks"), ("Qc", "Qd"), CARDS[4:7]
    spot.holes, spot.ours, spot.theirs = [mine], np.ones(1), np.zeros(len(COMBOS))
    spot.apart, spot.theirs[COMBOS.index(theirs)] = np.ones((1, len(COMBOS))), 1
    rest = [card for card in DECK if card not in (*mine, *theirs, *flop)]
    exact = np.mean([compare(mine, theirs, (*flop, *more)) for more in combinations(rest, 2)])
    assert 0.7 < exact < 0.95
    result = spot._end(play(*TO_TURN[:2]), 3, spot.ours, spot.theirs)
    assert result == pytest.approx(300 * exact, abs=300 * 0.08)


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
    assert players["stored"] is strategy
    flop = players["solving-flop"]
    assert type(flop) is SearchStrategy and flop.base is strategy
    assert flop.settings == replace(QUICK, first_street="flop")
    for name, bigger, street in (("both", True, "turn"), ("small-bets", False, "turn"),
                                 ("from-flop", True, "flop"), ("small-from-flop", False, "flop")):
        bot = players[name]
        assert type(bot) is ExploitingBot and bot.model is model and not bot.learning
        assert bot.solver.bigger_bets == bigger and bot.solver.reading.model is model
        assert bot.solver.settings == replace(QUICK, first_street=street)


def test_a_spot_meets_a_bot_that_has_learned_some_hands(prior, monkeypatch):
    seen, make = [], turns.make_players

    def watch(strategy, model, solving):
        seen.append(model.hands)
        return make(strategy, model, solving)

    class Quick:
        def __init__(self, hand, bot, known, rng):
            # The hands up to the turn were played by the bot that adapts without solving.
            assert type(bot) is AdaptiveBot and type(bot.strategy) is StubStrategy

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
    late = [turns.play_spot(StubStrategy(), prior, MANIAC, ("adapting",), 0, str(i), QUICK,
                            street="flop")[0] for i in range(10)]
    assert np.mean(late) > np.mean(values)  # more hands reach the flop than the turn
    never = StubStrategy(strong=(1, 0, 0), weak=(1, 0, 0))
    monkeypatch.setattr(weak.Person, "act", lambda self, view, rng: FOLD if view.to_call
                        else view.raise_to(view.max_raise_to))
    assert (turns.play_spot(never, prior, MANIAC, ("adapting", "solving"), 0, "a", QUICK)
            == 0).all()


@pytest.mark.parametrize("person, solves", [("stored", False), ("solved", True)])
def test_near_gto_players_can_be_met_too(prior, monkeypatch, person, solves):
    met, played = [], []

    class Quick:
        def __init__(self, hand, bot, known, rng):
            met.append(known)
            played.append(hand)

        def value(self, decide):
            return 1.0

    monkeypatch.setattr(turns, "Spot", Quick)
    strategy = StubStrategy()
    turns.play_spot(strategy, prior, person, ("adapting",), 5, "a", QUICK)
    assert (type(met[0]) is SearchStrategy) == solves
    assert (met[0].base if solves else met[0]) is strategy
    # The stub never raises to anything else before the flop, unlike the people of `weak`.
    raised = {event.action.raise_to for event in played[0].history[:2] if event.seat == 1
              and event.action.kind == "raise"}
    assert raised <= {action.raise_to for action in strategy.spot(Hand(CARDS, 1).view()).actions}


@pytest.mark.parametrize("person", turns.NEAR_GTO)
def test_near_gto_players_can_play_another_strategy(prior, monkeypatch, person):
    met = []

    class Quick:
        def __init__(self, hand, bot, known, rng):
            met.append(known)

        def value(self, decide):
            return 1.0

    monkeypatch.setattr(turns, "Spot", Quick)
    asked, ours, theirs = [], StubStrategy(), StubStrategy()
    monkeypatch.setattr(theirs, "decide", lambda view: asked.append(1) or StubStrategy.decide(ours, view))
    turns.play_spot(ours, prior, person, ("adapting",), 5, "a", QUICK, theirs=theirs)
    assert (met[0].base if person == "solved" else met[0]) is theirs
    assert asked  # also in the hands before


def test_a_near_gto_player_is_followed_like_anyone_else(prior):
    value = turns.play_spot(StubStrategy(), prior, "solved", ("adapting", "both"), 0, "c", QUICK)
    assert np.isfinite(value).all() and abs(value).max() < STACK


def test_other_stacks_are_only_compared_after_learning_with_full_ones(prior, monkeypatch):
    compared, learned = [], []

    class Quick:
        def __init__(self, hand, bot, known, rng):
            compared.append(hand.stack)

        def value(self, decide):
            return 1.0

    monkeypatch.setattr(turns, "Spot", Quick)
    monkeypatch.setattr(OpponentModel, "learn", lambda self, record: learned.append(record.stack))
    for i in range(5):
        turns.play_spot(StubStrategy(), prior, MANIAC, ("adapting",), 5, str(i), QUICK, stack=2500)
    assert set(compared) == {2500} and set(learned) == {STACK}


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


def test_the_command_takes_the_opponents_strategy_from_a_folder(prior, monkeypatch, tmp_path):
    ours, theirs, met, opened = StubStrategy(), StubStrategy(), [], []
    monkeypatch.setattr(turns, "make_strategy", lambda args: ours)
    monkeypatch.setattr(turns, "load_prior", lambda strategy, label: prior)
    monkeypatch.setattr(turns, "open_trained", lambda folder: opened.append(folder) or AnyStack(theirs))

    def play_spot(strategy, prior, person, players, *others, theirs, **more):
        met.append((strategy, person, theirs))
        return np.zeros(len(players))

    monkeypatch.setattr(turns, "play_spot", play_spot)
    path = tmp_path / "turns.json"
    command = ["turns", "--set", "gto", "--spots", "2", "--workers", "1", "--save", str(path)]
    monkeypatch.setattr("sys.argv", [*command, "--opponents-from", "other"])
    turns.main()
    assert opened == [Path("other")]
    assert met == [(ours, person, theirs) for _ in range(2) for person in turns.NEAR_GTO]
    assert json.loads(path.read_text())["opponents_from"] == "other"
    met.clear()
    monkeypatch.setattr("sys.argv", command)
    turns.main()
    assert {theirs for _, _, theirs in met} == {None}
    assert json.loads(path.read_text())["opponents_from"] == "own"


def test_the_command_saves_every_spot(prior, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(turns, "make_strategy", lambda args: StubStrategy())
    monkeypatch.setattr(turns, "load_prior", lambda strategy, label: prior)
    met = []

    def play_spot(strategy, prior, person, players, hands, name, street, stack, theirs):
        met.append(person.habits)
        assert hands == 50 and street == "turn" and stack == 3000 and theirs is None
        return np.arange(len(players), dtype=float)

    monkeypatch.setattr(turns, "play_spot", play_spot)
    path = tmp_path / "new" / "turns.json"
    common = ["turns", "--workers", "1", "--players", "solving", "both", "--over", "solving"]
    monkeypatch.setattr("sys.argv", [*common, "--spots", "3", "--hands", "50", "--seed", "9",
                                     "--stack", "30", "--save", str(path)])
    turns.main()
    assert len(set(met)) == 3 * len(weak.PRACTICE)
    saved = json.loads(path.read_text())
    assert saved["stack"] == 30 and saved["seed"] == 9 and saved["hands"] == 50 and saved["set"] == "practice"
    assert list(saved["chips_by_spot"]) == list(weak.PRACTICE)
    assert saved["chips_by_spot"]["nit"] == {"solving": [0.0] * 3, "both": [1.0] * 3}
    assert "both over solving: +1.0 ± 0.0" in capsys.readouterr().out
    for wrong in (["--spots", "1"], ["--hands", "-1"], ["--stack", "101"], ["--stack", "0"],
                  ["--opponents-from", "x"], ["--over", "adapting"]):
        monkeypatch.setattr("sys.argv", [*common, *wrong])
        with pytest.raises(SystemExit):
            turns.main()



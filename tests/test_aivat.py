"""Taking the luck out of finished hands. What is taken out must be zero on average."""

from dataclasses import replace
from itertools import permutations
from random import Random

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot.adapting.adaptive import AdaptiveBot
from pokerbot.game.boards import HOLDS, combo_index
from pokerbot.game.cards import COMBOS, DECK, compare
from pokerbot.game.table import CALL, CHECK, FOLD, Action, BoardDealt, Hand
from pokerbot.measuring import aivat
from pokerbot.measuring.aivat import PARTS, as_played_by, chances, outcomes, score
from pokerbot.opponents.scripted import OPPONENTS
from pokerbot.solving.search import SearchStrategy, views
from pokerbot.strategies.bot import GtoBot
from pokerbot.strategies.strategy import Decision
from test_search import QUICK

CARDS = ("Ac", "Kc", "7d", "7s", "Ah", "9c", "4d", "2h", "Js")
STACK = 20_000


def play(*actions, cards=CARDS, button=0, stack=STACK):
    hand = Hand(cards, button, stack)
    for action in actions:
        hand.act(action)
    return hand


def raise_to(amount):
    return Action("raise", amount)


def part(result, name):
    return result.parts[PARTS.index(name)]


@pytest.mark.parametrize("board", [("Ah", "9c", "4d", "2h"), ("Ah", "9c", "4d", "2h", "Js")])
def test_outcomes_are_exact_from_the_turn_on(board):
    theirs = "7d", "7s"
    results = outcomes(theirs, board)
    for hole in (("Ac", "Kc"), ("8h", "8d"), ("Js", "Jd"), ("3c", "5c")):
        if set(hole) & set(board):
            continue
        rest = [card for card in DECK if card not in (*hole, *theirs, *board)]
        runouts = [()] if len(board) == 5 else [(card,) for card in rest]
        exact = np.mean([compare(hole, theirs, board + runout) for runout in runouts])
        assert results[combo_index(hole)] == pytest.approx(exact)
    assert results[combo_index(("7d", "8c"))] == 0  # cannot be dealt


def test_earlier_outcomes_are_close():
    theirs = ("7d", "7s")
    assert outcomes(theirs, ())[combo_index(("Ac", "Kc"))] == pytest.approx(-0.06, abs=0.05)
    # Another order of the flop tries other cards to come.
    flop = np.mean([outcomes(theirs, board)[combo_index(("Ac", "Kc"))]
                    for board in permutations(("Ah", "9c", "4d"))])
    rest = [card for card in DECK if card not in ("Ac", "Kc", *theirs, "Ah", "9c", "4d")]
    exact = np.mean([compare(("Ac", "Kc"), theirs, ("Ah", "9c", "4d", a, b))
                     for i, a in enumerate(rest) for b in rest[:i]])
    assert flop == pytest.approx(exact, abs=0.08)


def test_the_flop_is_judged_without_knowing_the_cards_to_come():
    actions, bot = (raise_to(300), CALL, *[CHECK] * 6), GtoBot(StubStrategy())
    first, second = (score(play(*actions, cards=(*CARDS[:7], *later)), bot)
                     for later in (("2h", "Js"), ("Ad", "As")))
    assert part(first, "flop cards") == part(second, "flop cards") != 0
    assert part(first, "turn cards") != part(second, "turn cards")


def test_the_luck_of_a_river_card_is_zero_over_all_of_them():
    """Weighed by how likely each card is, given what the bot can have."""
    bot = GtoBot(StubStrategy(strong=(0, 0.2, 0.8), weak=(0.3, 0.6, 0.1)))
    turn = CARDS[4:8]
    actions = (raise_to(300), CALL, CHECK, raise_to(600), CALL, CHECK, CHECK)
    total = weight = 0.0
    for river in DECK:
        if river in (*CARDS[2:4], *turn):
            continue
        # Any cards will do for the bot, because its result is averaged over all that it can have.
        mine = CARDS[:2] if river not in CARDS[:2] else ("Qc", "Qh")
        hand = play(*actions, CHECK, CHECK, cards=(*mine, *CARDS[2:8], river))
        # How likely this river is: the bot's hands that leave it in the pack.
        ours = np.ones(len(COMBOS))
        for card in (*CARDS[2:4], *turn, river):
            ours[HOLDS[card]] = 0
        for view, action in views(hand.button, STACK, hand.history):
            if view.seat == 0 and view.street != "river":
                ours *= chances(bot, view, ours)[action]
        total += ours.sum() * part(score(hand, bot), "river cards")
        weight += ours.sum() * 900
    assert total / weight == pytest.approx(0, abs=1e-9)


def test_the_luck_of_a_choice_is_zero_over_all_of_them():
    bot = GtoBot(StubStrategy(strong=(0, 0.2, 0.8), weak=(0.3, 0.6, 0.1)))
    first = play().view()
    options = chances(bot, first, np.ones(len(COMBOS)))
    ours = np.ones(len(COMBOS))
    ours[HOLDS["7d"] | HOLDS["7s"]] = 0
    # Each choice, and a way for the hand to end without another choice before the flop.
    hands = {FOLD: play(FOLD), raise_to(300): play(raise_to(300), FOLD),
             CALL: play(CALL, CHECK, raise_to(200), FOLD)}
    assert set(options) == set(hands)
    names = ("preflop fold", "preflop stay", "preflop raise")
    luck = {action: np.array([part(score(hand, bot), name) for name in names])
            for action, hand in hands.items()}
    average = sum(options[action] @ ours / ours.sum() * luck[action] for action in hands)
    assert average == pytest.approx(0, abs=1e-9)
    assert all(abs(luck[action]).max() > 10 for action in hands)


def test_a_raise_is_judged_by_how_often_their_cards_fold():
    strategy = StubStrategy(strong=(0, 1, 0), weak=(1, 0, 0))
    view = play().view()
    guesses = [aivat._guess(strategy, view, raise_to(300), 0.5, theirs)
               for theirs in (("Ah", "Ad"), ("7d", "2s"))]
    # Aces call, so half of the 300 chips is won on average. The others fold their big blind.
    assert guesses == [("raise", 150), ("raise", 100)]


def test_an_all_in_counts_as_the_average_over_the_bots_hands_and_the_cards_to_come():
    always = GtoBot(StubStrategy(strong=(0, 0, 1), weak=(0, 0, 1)))
    always.strategy.spot = lambda view, spot=always.strategy.spot: _only_all_in(spot(view), view)
    result = score(play(raise_to(STACK), CALL), always)
    ours = np.ones(len(COMBOS))
    ours[HOLDS["7d"] | HOLDS["7s"]] = 0
    exact = ours @ outcomes(("7d", "7s"), ()) / ours.sum()
    assert result.chips == play(raise_to(STACK), CALL).winnings()[0]
    assert result.average == pytest.approx(exact * STACK)
    assert not result.parts.any()  # it had one choice, and the cards are in the average


def _only_all_in(spot, view):
    return replace(spot, actions=(FOLD, view.passive, raise_to(view.max_raise_to)))


@pytest.mark.parametrize("opponent", ["solid", "calls-too-much"])
def test_the_luck_is_zero_on_average_and_worth_removing(opponent):
    bot, other = GtoBot(StubStrategy()), OPPONENTS[opponent]()
    scores = []
    for number in range(700):
        rng = Random(f"{opponent}-{number}")
        hand = Hand.deal(rng, number % 2, STACK)
        while not hand.finished:
            hand.act((bot, other)[hand.actor].act(hand.view(), rng))
        scores.append(score(hand, bot))
    luck = np.array([[s.chips - s.average, *s.parts] for s in scores])
    error = luck.std(axis=0) / np.sqrt(len(luck))
    assert (np.abs(luck.mean(axis=0)) < 4 * error + 1e-9).all()
    assert np.std([s.fair() for s in scores]) < 0.75 * np.std([s.chips for s in scores])


def test_solved_streets_are_scored_too():
    bot = GtoBot(SearchStrategy(StubStrategy(), QUICK))
    rng = Random(4)
    hand = play(raise_to(300), CALL, CHECK, CHECK)
    while not hand.finished:
        view = hand.view()
        hand.act(bot.act(view, rng) if view.seat == 0 else view.passive)
    result = score(hand, bot)
    assert np.isfinite(result.fair())
    assert part(result, "river cards") != 0


class Shifter(AdaptiveBot):
    """An adapting bot that moves all its play to checking or calling."""

    def __init__(self, strategy, trust):
        self.strategy = strategy
        self.model = type("Model", (), {"trust": trust})
        self.asked = 0

    def adjust(self, view, base):
        self.asked += 1
        return Decision(base.actions, tuple(float(a.kind in ("check", "call")) for a in base.actions),
                        base.source)


def test_the_adapting_bot_is_scored_by_what_it_really_did():
    view, everyone = play().view(), np.ones(len(COMBOS))
    shifted = chances(Shifter(StubStrategy(), 0.5), view, everyone)
    assert (shifted[CALL] == 1).all() and not shifted[FOLD].any()
    unsure = Shifter(StubStrategy(), aivat.LEAST_TRUST / 2)
    plain = chances(GtoBot(StubStrategy()), view, everyone)
    for action, chance in chances(unsure, view, everyone).items():
        assert (chance == plain[action]).all()
    assert not unsure.asked


def test_hands_of_one_bot_give_the_exact_result_of_another():
    """With 2 big blinds each, against a player who folds to an all in and goes all in over a call."""
    endings = [play(*actions, stack=200) for actions in (
        (FOLD,), (raise_to(200), FOLD), (CALL, raise_to(200), FOLD), (CALL, raise_to(200), CALL))]
    first = GtoBot(StubStrategy(strong=(0, 0.2, 0.8), weak=(0.3, 0.6, 0.1)))
    second = GtoBot(StubStrategy(strong=(0, 0.9, 0.1), weak=(0.7, 0.2, 0.1)))
    folds = GtoBot(StubStrategy(strong=(1, 0, 0), weak=(1, 0, 0)))  # it only plays one of them
    played = [score(hand, first) for hand in endings]
    assert sum(result.reach for result in played) == pytest.approx(1)
    for other in (first, second, folds):
        real = 0.0
        for hand in endings:
            try:
                result = score(hand, other)
            except ValueError:
                continue
            real += result.reach * result.average
        said = [as_played_by(other, hand, result) for hand, result in zip(endings, played)]
        estimate, counted = (sum(result.reach * pair[i] for result, pair in zip(played, said))
                             for i in (0, 1))
        assert estimate == pytest.approx(real)
        assert counted == pytest.approx(1)
    never_folds = GtoBot(StubStrategy(strong=(0, 0.2, 0.8), weak=(0, 0.6, 0.4)))
    possible = [endings[1], endings[3]]
    played = [score(hand, never_folds) for hand in possible]
    assert sum(result.reach for result in played) == pytest.approx(1)
    counted = sum(result.reach * as_played_by(second, hand, result)[1]
                  for hand, result in zip(possible, played))
    assert counted < 0.8  # the second bot also folds, and these hands can't tell what that costs


def test_cards_on_the_board_change_how_often_a_hand_happens_unless_both_are_all_in():
    bot = GtoBot(StubStrategy())
    early = play(raise_to(300), CALL)  # and then it is checked down
    while not early.finished:
        early.act(CHECK)
    calls = np.ones(len(COMBOS))
    calls[HOLDS["7d"] | HOLDS["7s"]] = 0
    dealt, played = calls.sum(), views(0, STACK, early.history)
    for event in early.history:
        if isinstance(event, BoardDealt):
            for card in event.cards:
                calls[HOLDS[card]] = 0
            continue
        view, action = next(played)
        if event.seat == 0:
            calls = calls * chances(bot, view, calls)[action]
    assert score(early, bot).reach == pytest.approx(calls.sum() / dealt)
    # All in before the flop, the cards that follow say nothing about the bot's betting.
    always = GtoBot(StubStrategy(strong=(0, 0, 1), weak=(0, 0, 1)))
    always.strategy.spot = lambda view, spot=always.strategy.spot: _only_all_in(spot(view), view)
    assert score(play(raise_to(STACK), CALL), always).reach == pytest.approx(1)


def test_a_hand_that_the_bot_cannot_have_played_is_refused():
    with pytest.raises(ValueError, match="could not raise to 777"):
        score(play(raise_to(777), FOLD), GtoBot(StubStrategy()))
    with pytest.raises(ValueError, match="never plays a hand this way"):
        score(play(FOLD), GtoBot(StubStrategy(weak=(0, 0.5, 0.5))))

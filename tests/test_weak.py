import math
from dataclasses import asdict, fields, replace
from random import Random

import numpy as np
import pytest

from pokerbot.game.cards import DECK
from pokerbot.game.table import BIG_BLIND, CALL, FOLD, STACK, STREETS, Action, Hand
from pokerbot.measuring.attack import Attacker, attack_hand
from pokerbot.measuring.sessions import play_session
from pokerbot.opponents.weak import (
    AVERAGE, FLUSH, FULL_HOUSE, NOTHING, ON_THE_BOARD, PRACTICE, SHARE, Habits, Kind, KnownPerson,
    Person, _limit, favourites, feel,
)
from pokerbot.strategies.bot import GtoBot

CHECK = Action("check")
WAYS = {name: 6 if len(name) == 2 else 4 if name[2] == "s" else 12
        for name in favourites(1.0, 1.0, 1.0)}  # how many ways to deal each starting hand

# Made up for these tests, so that fitting `AVERAGE` to other people changes nothing here.
SOMEONE = Habits(
    opens=0.35, limps=0.4, raises_limps=0.2, defends=0.55, reraises=0.06, stands=0.25,
    all_in_with=0.05, fears_raises=0.45, likes_aces=6.0, likes_suited=6.0, likes_close=8.0,
    mixes=0.02, open_size=3.0, calls_with=0.3, raises_with=0.8, bets_with=0.58,
    fears_size=0.06, fears_later=0.03, fears_reraise=0.15, chases=0.3, continues=0.5, barrels=0.2,
    stabs=0.15, river_bluffs=1.0, bluff_raises=0.04, leads=0.1, traps=0.15, flat_calls=0.15,
    bet_size=0.6, raise_times=3.0, tell=0.0, acts_like=0.6, wavers=0.05, hunches=0.0,
    unsteady=0.05)


def cards(text):
    return tuple(text.split())


def spot(hole, board="", actions=(), button=0, theirs="2c 2d", stack=STACK):
    """Seat 0's view with `hole`, after `actions` of both players."""
    used = cards(hole) + cards(theirs) + cards(board)
    rest = [card for card in cards("3c 4d 8h 9s Jc Qd 5h 6s Tc Kd") if card not in used]
    hand = Hand([*used, *rest], button, stack)
    for action in actions:
        hand.act(action)
    view = hand.view()
    assert view.seat == 0 and view.hole == cards(hole)
    return view


def raise_to(amount):
    return Action("raise", amount)


def facing_flop_bet(hole, board, bet, button=0):
    """Seat 0 called a raise to 300 in the big blind or raised it, and now faces a bet."""
    return spot(hole, board, [raise_to(300), CALL, raise_to(bet)], button)


def folding(habits, view):
    return Person(habits).decide(view).probability(FOLD)


def raising(habits, view):
    decision = Person(habits).decide(view)
    return sum(p for a, p in zip(decision.actions, decision.probabilities) if a.kind == "raise")


# How a hand feels


def test_better_hands_feel_better():
    board = cards("Kc 9d 4s")
    # The other card counts next to a pair, and a pair in the hand goes by the cards above it.
    order = ["7h 2h", "Ah 3h", "4h 3h", "4h Ah", "9h 3h", "9h Ah", "Kh 3h", "Kh Qh", "Ah As",
             "Kh 9h", "4h 9h", "4h 4c", "Kh Ks"]
    values = [feel(cards(hole), board).made for hole in order]
    pairs = [feel(cards(hole), board).made for hole in ("2h 2s", "7h 7s", "Qh Qs", "Ah As")]
    low_board = [feel(cards(hole), cards("9c 7d 4s")).made for hole in ("Th Ts", "Kh Ks")]
    assert all(worse <= better for worse, better in zip(values, values[1:]))
    assert len(set(values)) == len(values) - 2  # sets are all the same, and so are two pairs
    assert values[0] < 0.2 < values[1] < 0.35 < values[2] and values[5] < 0.55 < values[6]
    assert pairs[0] == pairs[1] < pairs[2] < 0.55 < 0.7 < pairs[3]
    assert 0.7 < low_board[0] < low_board[1]


@pytest.mark.parametrize("hole, board, made", [
    ("Ah 3h", "Kh 9h 4h", FLUSH), ("Kh Ks", "Kc 9d 9s", FULL_HOUSE),
    ("7h 2h", "Ks Qd Jc Tc 9s", ON_THE_BOARD), ("7h 2h", "Ks Kd Jc Jh As", NOTHING),
    ("Kh 3h", "Kc Kd 9s 9d 9c", FULL_HOUSE)])
def test_big_hands_and_hands_on_the_board(hole, board, made):
    assert feel(cards(hole), cards(board)).made == made


def test_a_pair_on_the_board_is_nobodys_pair():
    assert feel(cards("7h 3h"), cards("Kc Kd 9s")).made < 0.2
    assert feel(cards("Ah 3h"), cards("Kc Kd 9s")).made == feel(cards("Ah 3h"),
                                                                cards("Kc Qd 9s")).made
    # One real pair next to it is still one pair, not two.
    assert feel(cards("9h 3h"), cards("Kc Kd 9s")).made < 0.6


def test_four_to_a_flush_or_straight_on_the_board_is_scary():
    calm = feel(cards("Kh Qh"), cards("Kc 9d 4s 2c")).made
    assert feel(cards("Kh Qh"), cards("Kc 9c 4c 2c")).made < calm
    assert feel(cards("Kh 2h"), cards("Kc Qd Js Tc")).made < calm
    assert feel(cards("Ah Qh"), cards("Kc Jd Ts 9c")).made > calm  # it has the straight


@pytest.mark.parametrize("hole, board, draw", [
    ("Ah 3h", "Kh 9h 4s", 1.0), ("8h 7s", "9d 6c 2s", 0.9), ("8h 7s", "9d 5c 2s", 0.4),
    ("8h 7h", "9h 6h 2s", 1.2), ("Ah 3s", "Kh 9d 4s", 0.0), ("Ah 3h", "Kh 9h 4s 2c 8d", 0.0),
    ("Ah 3h", "Kh 9h 4h", 0.0), ("2s 3s", "9h 8h 7h 6h", 0.0), ("Ah Ks", "Qd Jc 2s", 0.4),
    ("Ah 2s", "3d 4c 9s", 0.4)])
def test_draws(hole, board, draw):
    assert feel(cards(hole), cards(board)).draw == pytest.approx(draw)


def test_favourite_starting_hands():
    places = favourites(6.0, 6.0, 8.0)
    assert len(places) == 169 and 0 < min(places.values()) and max(places.values()) < 1
    assert max(places, key=places.get) in ("32o", "42o", "52o", "62o", "72o")
    assert places["AA"] < places["KK"] < places["AKo"] < places["22"] < places["K9o"]
    assert places["AKs"] < places["AKo"] and places["76s"] < places["76o"] < places["K8o"]
    assert places["87o"] < places["86o"] < places["85o"] < places["84o"] < places["83o"]
    assert sum(places[name] * WAYS[name] for name in places) / 1326 == pytest.approx(0.5)
    assert favourites(6.0, 9.0, 8.0)["72s"] < places["72s"]
    assert favourites(9.0, 6.0, 8.0)["A7o"] < places["A7o"]
    assert favourites(6.0, 6.0, 12.0)["65o"] < places["65o"]


@pytest.mark.parametrize("blur", [0.005, 0.02, 0.1, 0.4])
@pytest.mark.parametrize("share", [0.01, 0.15, 0.6, 0.97])
def test_a_limit_plays_its_share_of_the_hands(share, blur):
    limit, places = _limit(share, blur), (np.arange(20_000) + 0.5) / 20_000
    distance = np.clip((limit - places) / blur, -50, 50)
    assert np.mean(1 / (1 + np.exp(-distance))) == pytest.approx(share, abs=0.004)


def test_a_limit_for_every_hand_or_hardly_any():
    assert _limit(1.0, 0.1) > 2 and _limit(1e-6, 0.1) < -1


# What people do


def check_every_choice(name, kind):
    """Every choice is legal, never folds for free, and depends only on the view."""
    rng, streets = Random(name), set()
    for number in range(150):
        person = kind.meet(f"{name}-{number}")
        hand = Hand.deal(rng, number % 2, rng.choice([10_000, 10_000, 2_000, 350]))
        person.new_hand()
        while not hand.finished:
            view = hand.view()
            decision = person.decide(view)
            streets.add(view.street)
            assert sum(decision.probabilities) == pytest.approx(1)
            assert min(decision.probabilities) >= -1e-12
            assert len(set(decision.actions)) == len(decision.actions)
            assert view.to_call or FOLD not in decision.actions
            assert decision == person.decide(view)  # it remembers nothing within a hand
            for action in decision.actions:  # the table refuses anything illegal
                trial = Hand([*hand.holes[0], *hand.holes[1], *hand.runout], hand.button,
                             hand.stack)
                for event in hand.history:
                    if hasattr(event, "action"):
                        trial.act(event.action)
                trial.act(action)
            hand.act(rng.choice([a for a in decision.actions if a != FOLD]))
    assert streets == {"preflop", "flop", "turn", "river"}


@pytest.mark.parametrize("name", PRACTICE)
def test_every_choice_is_legal_and_never_folds_for_free(name):
    check_every_choice(name, PRACTICE[name])


def test_act_follows_the_chances():
    view = facing_flop_bet("9h 3h", "Kc 9d 4s", 400)
    person, rng = Person(replace(SOMEONE, calls_with=0.5)), Random(1)
    decision = person.decide(view)
    assert 0.2 < decision.probability(FOLD) < 0.8
    folds = sum(person.act(view, rng) == FOLD for _ in range(4000)) / 4000
    assert folds == pytest.approx(decision.probability(FOLD), abs=0.03)


def every_hand(habits, actions=(), button=0, stack=STACK):
    """How often `habits` fold, call and raise, over all starting hands."""
    totals = np.zeros(3)
    for name, ways in WAYS.items():
        hole = f"{name[0]}h {name[1]}{'h' if name.endswith('s') else 's'}"
        theirs = "2c 2d" if "2" not in name else "3c 3d"
        view = spot(hole, "", actions, button, theirs, stack)
        fold, more = folding(habits, view), raising(habits, view)
        totals += np.array([fold, 1 - fold - more, more]) * ways / 1326
    return pytest.approx(totals, abs=0.015)


@pytest.mark.parametrize("mixes", [0.02, 0.1])
def test_plays_the_share_of_hands_that_its_habits_say(mixes):
    habits = replace(SOMEONE, mixes=mixes)
    assert [0.65 * 0.6, 0.65 * 0.4, 0.35] == every_hand(habits)
    assert [0.65, 0, 0.35] == every_hand(replace(habits, limps=0.0))
    assert [0, 0.8, 0.2] == every_hand(habits, [CALL], 1)
    assert [0.45, 0.49, 0.06] == every_hand(habits, [raise_to(250)], 1)
    assert [0.75, 0.2, 0.05] == every_hand(habits, [raise_to(300), raise_to(800)])


def test_first_action_before_the_flop():
    picky = replace(SOMEONE, opens=0.2, limps=0.4)
    assert folding(picky, spot("Ah Ad")) < 0.01 and folding(picky, spot("7h 3d")) > 0.98
    # It raises 0.2 of the 0.52 that it plays, good hands more often, but it also calls with those.
    mixed = replace(picky, mixes=0.1)
    chances = [raising(mixed, spot(hole)) for hole in ("Ah Ad", "Kh Jd", "Qh 9d")]
    assert 0.7 > chances[0] > chances[1] > 1.3 * chances[2] > 0.2
    assert chances[0] == pytest.approx(chance(_limit(0.2 / 0.52, 0.4), 0.4), abs=0.01)
    never = replace(picky, limps=0.0)
    assert raising(never, spot("Ah Ad")) > 0.98 and folding(never, spot("Jh 8d")) > 0.9
    assert folding(replace(never, opens=0.0), spot("Ah Ad")) > 1 - 1e-6
    big = Person(replace(picky, open_size=4.0)).decide(spot("Ah Ad"))
    assert raise_to(400) in big.actions


def test_facing_raises_before_the_flop():
    small, large = (spot("Jh 8d", "", [raise_to(size)], button=1) for size in (250, 2_000))
    assert folding(SOMEONE, small) < 0.5 < folding(SOMEONE, large)
    assert folding(replace(SOMEONE, fears_raises=0.05), large) < folding(SOMEONE, large)
    assert folding(replace(SOMEONE, defends=0.2), small) > 0.95
    assert raising(replace(SOMEONE, reraises=0.4), spot("Ah 9d", "", [raise_to(250)], button=1)) > (
        10 * raising(SOMEONE, spot("Ah 9d", "", [raise_to(250)], button=1)))
    again = spot("Jh 8d", "", [raise_to(300), raise_to(900)])
    assert folding(replace(SOMEONE, stands=0.7), again) < 0.1 < 0.9 < folding(SOMEONE, again)
    assert raising(SOMEONE, spot("Ah Ad", "", [raise_to(300), raise_to(900)])) > 0.5


def test_big_blind_may_raise_after_a_call():
    view = spot("Ah Ad", "", [CALL], button=1)
    assert raising(SOMEONE, view) > 0.9 and raising(replace(SOMEONE, raises_limps=0.0), view) < 1e-6


def test_calling_after_the_flop():
    board = "Kc 9d 4s"
    pair = facing_flop_bet("4h 3h", board, 400)
    assert folding(replace(SOMEONE, calls_with=0.2), pair) < 0.05
    assert folding(replace(SOMEONE, calls_with=0.6), pair) > 0.9
    cheap, dear = (facing_flop_bet("9h 3h", board, bet) for bet in (150, 1_800))
    scared = replace(SOMEONE, calls_with=0.4, fears_size=0.15)
    assert folding(scared, cheap) < 0.05 < 0.6 < folding(scared, dear)
    assert folding(replace(scared, fears_size=0.0), cheap) == pytest.approx(
        folding(replace(scared, fears_size=0.0), dear))
    draw = facing_flop_bet("8h 7s", "9d 6c 2s", 600)
    assert folding(replace(SOMEONE, chases=0.8), draw) < 0.01
    assert folding(replace(SOMEONE, chases=0.0), draw) > 0.8


def test_later_streets_and_reraises_need_more():
    calls = [raise_to(300), CALL, CHECK, CHECK]
    river = spot("4h 3h", "Kc 9d 4s 2h Js", [*calls, *calls[2:], raise_to(300)])
    afraid = replace(SOMEONE, calls_with=0.33, fears_later=0.1)
    assert folding(afraid, facing_flop_bet("4h 3h", "Kc 9d 4s", 300)) < 0.5 < folding(afraid, river)
    # The flop is checked to seat 0, who bets and is raised.
    raised = spot("Kh 3h", "Kc 9d 4s", [raise_to(300), CALL, CHECK, raise_to(300),
                                        raise_to(1_000)])
    assert folding(replace(SOMEONE, fears_reraise=0.6), raised) > 0.9
    assert folding(replace(SOMEONE, fears_reraise=0.0), raised) < 0.1


def test_betting_after_the_flop():
    free = [raise_to(300), CALL, CHECK]  # seat 0 raised before the flop
    strong, weak = (spot(hole, "Kc 9d 4s", free) for hole in ("Kh 9h", "7h 2h"))
    assert raising(replace(SOMEONE, traps=0.01), strong) > 0.9
    assert raising(replace(SOMEONE, traps=0.9), strong) < 0.4
    assert raising(replace(SOMEONE, continues=0.9), weak) == pytest.approx(0.9, abs=0.02)
    # Seat 0 did not raise before this flop, and nobody bet it, so another habit decides.
    checked = spot("7h 2h", "Kc 9d 4s 3s", [raise_to(300), CALL, *[CHECK] * 2], button=1)
    assert raising(replace(SOMEONE, continues=0.9, barrels=0.9, stabs=0.1), checked) == (
        pytest.approx(0.1, abs=0.02))
    turn = spot("7h 2h", "Kc 9d 4s 3s", [*free, raise_to(300), CALL, CHECK])
    assert raising(replace(SOMEONE, continues=0.9, barrels=0.3), turn) == pytest.approx(
        0.3, abs=0.02)
    river = spot("7h 2h", "Kc 9d 4s 3s Js", [*free, raise_to(300), CALL, *[CHECK] * 3])
    assert raising(replace(SOMEONE, barrels=0.2, stabs=0.2, river_bluffs=3.0), river) > 0.5


def test_nearly_always_checks_to_whoever_bet_last():
    # Seat 0 only called, so the other player is expected to go on betting.
    habits = replace(SOMEONE, leads=0.12, stabs=0.9, continues=0.9, barrels=0.9, traps=0.0)
    actions, board = [raise_to(300), CALL], "Kc 9d 4s 3s 8c".split()
    for cards_out, street in ((3, "flop"), (4, "turn"), (5, "river")):
        for hole in ("Kh 9h", "9h 7h", "Qh 7h"):
            view = spot(hole, " ".join(board[:cards_out]), actions, button=1)
            assert view.street == street and not view.to_call
            if street == "river" and hole == "Kh 9h":
                assert 0.35 < raising(habits, view) < 0.42
            else:
                assert raising(habits, view) == pytest.approx(0.12, abs=0.002)
        # The other player bets this street too, and is called.
        actions += [CHECK, raise_to(300), CALL]
    # Once the other player has checked a street, seat 0 no longer waits.
    after = spot("Kh 9h", "Kc 9d 4s 3s", [raise_to(300), CALL, CHECK, CHECK], button=1)
    assert raising(habits, after) > 0.95
    # Nor does it wait with the other player's check in front of it.
    behind = spot("Kh 9h", "Kc 9d 4s", [CALL, raise_to(300), CALL, CHECK])
    assert raising(habits, behind) > 0.95


def test_bets_less_when_nobody_has_shown_weakness():
    habits = replace(SOMEONE, stabs=0.4)
    first = spot("7h 2h", "Kc 9d 4s", [CALL, CHECK], button=1)
    second = spot("7h 2h", "Kc 9d 4s", [CALL, CHECK, CHECK])
    assert raising(habits, first) == pytest.approx(0.2, abs=0.02)
    assert raising(habits, second) == pytest.approx(0.4, abs=0.02)


def test_checks_great_hands_more_early_and_when_first():
    habits = replace(SOMEONE, traps=0.2, bets_with=0.3, continues=0.0, barrels=0.0, stabs=0.0)
    raised, limped, checks = [raise_to(300), CALL], [CALL, CHECK], [CHECK, CHECK]
    bet, board = [raise_to(300), CALL], "Kc 9d 4s 3s 8c"
    flop, turn, river = board[:8], board[:11], board
    for board, actions, button, hides in (
            (flop, [*raised, CHECK], 0, 1.4),
            (turn, [*raised, CHECK, *bet, CHECK], 0, 1.0),
            (river, [*raised, *[CHECK, *bet] * 2, CHECK], 0, 0.4),
            (flop, [CALL, *raised], 1, 2.1),
            (turn, [CALL, *raised, *bet], 1, 1.5),
            (river, [CALL, *raised, *bet, *bet], 1, 1.2),
            (turn, [*raised, *checks], 1, 1.5 * 1.8),
            (turn, [*limped, *checks, CHECK], 0, 1.0 * 1.8),
            (flop, limped, 1, 2.1 * 1.8)):
        # A set feels great beyond doubt, and it is far over the limit for betting.
        view = spot("9h 9s", board, actions, button)
        great = chance(feel(view.hole, view.board).made - 0.76)
        assert great > 0.95
        assert raising(habits, view) == pytest.approx(1 - 0.2 * hides * great, abs=0.003)
    # However much someone likes to hide a hand, now and then it is bet.
    always = replace(habits, traps=0.9)
    assert raising(always, view) == pytest.approx(1 - 0.95 * great, abs=0.003)


def test_a_middling_hand_checks_the_river():
    turn = [raise_to(300), CALL, CHECK, raise_to(300), CALL, CHECK]
    keen = replace(SOMEONE, continues=0.9, barrels=0.9)
    # Betting on is a routine, whatever the hand, until one that may win without a bet can wait.
    assert raising(keen, spot("9h 2h", "Kc 9d 4s", turn[:3])) > 0.9
    assert raising(keen, spot("9h 2h", "Kc 9d 4s 3s", turn)) > 0.9
    river = "Kc 9d 4s 3s Jd"
    assert raising(keen, spot("9h 2h", river, [*turn, *turn[3:]])) < 0.5
    assert raising(keen, spot("7h 2h", river, [*turn, *turn[3:]])) > 0.85


def test_raising_a_bet():
    good, poor = (facing_flop_bet(hole, "Kc 9d 4s", 400) for hole in ("Kh 9h", "7h 2h"))
    assert raising(replace(SOMEONE, raises_with=0.7), good) > 0.7
    assert raising(replace(SOMEONE, raises_with=1.1), good) < 0.05
    assert raising(replace(SOMEONE, bluff_raises=0.3), poor) == pytest.approx(0.3, abs=0.02)
    # With a great hand some only call, and the others raise.
    sly = replace(SOMEONE, raises_with=0.5, flat_calls=0.6, bluff_raises=0.0)
    assert raising(sly, good) == pytest.approx(1 - 0.6 * chance(0.82 - 0.76), abs=0.01)
    # Only those who nearly always do so just call with the very best hands too.
    great = facing_flop_bet("9h 9s", "Kc 9d 4s", 400)
    for flat_calls, calls in ((0.6, 0.017), (0.8, 0.168), (0.95, 0.663)):
        assert raising(replace(sly, flat_calls=flat_calls), great) == pytest.approx(
            1 - calls, abs=0.05)
    assert folding(sly, great) < 0.01
    # Half of the hands that would not be raised for their value are raised all the same.
    wild = raising(replace(sly, bluff_raises=0.5), great)
    assert 1 - wild == pytest.approx((1 - raising(sly, great)) / 2)
    decision = Person(replace(SOMEONE, raise_times=2.0)).decide(good)
    assert raise_to(800) in decision.actions


def average_bet(habits, hole):
    decision = Person(habits).decide(spot(hole, "Kc 9d 4s", [raise_to(300), CALL, CHECK]))
    bets = [(a.raise_to, p) for a, p in zip(decision.actions, decision.probabilities)
            if a.kind == "raise"]
    return sum(size * p for size, p in bets) / sum(p for _, p in bets)


def test_a_tell_shows_in_the_size():
    for tell, bigger in ((0.8, "Kh 9h"), (-0.8, "7h 2h")):
        smaller = {"Kh 9h": "7h 2h", "7h 2h": "Kh 9h"}[bigger]
        habits = replace(SOMEONE, tell=tell)
        assert average_bet(habits, bigger) > 1.2 * average_bet(habits, smaller)
    assert average_bet(SOMEONE, "Kh 9h") == pytest.approx(average_bet(SOMEONE, "7h 2h"))


def test_goes_all_in_when_most_of_the_stack_would_be_in():
    view = facing_flop_bet("Kh 9h", "Kc 9d 4s", 4_000)
    assert [a for a in Person(SOMEONE).decide(view).actions if a.kind == "raise"] == [
        raise_to(view.max_raise_to)]


def test_calls_with_its_raising_hands_when_it_cannot_raise():
    view = facing_flop_bet("Kh 9h", "Kc 9d 4s", 9_700)
    assert not view.can_raise
    decision = Person(replace(SOMEONE, raises_with=0.5)).decide(view)
    assert set(decision.actions) == {FOLD, CALL} and decision.probability(CALL) > 0.9


# The exact chances, worked out by hand


SECOND = -0.035  # who acts second needs this much less to go on


def chance(distance, blur=0.05):
    return 1 / (1 + math.exp(-distance / blur))


def fold_chance(made, need, feels=None, blur=0.05, hunches=0.0):
    """How often a hand folds. With a draw it `feels` better, and what feels great goes on."""
    feels = feels or made
    going_on = chance(feels - need, blur) * (1 - hunches)
    return (1 - going_on) * (1 - chance(feels - 0.76))


def test_a_very_low_price_does_not_make_anyone_play_everything():
    worst = spot("7h 2d", "", [raise_to(200)], button=1, theirs="8c 8d")
    assert folding(replace(SOMEONE, defends=0.99), worst) > 0.5


def test_a_higher_price_means_fewer_reraises():
    keen = replace(SOMEONE, reraises=0.4)
    small, large = (spot("Kh Td", "", [raise_to(size)], button=1) for size in (250, 1_500))
    assert raising(keen, small) > 0.75 and raising(keen, large) < 0.2
    # A lower price than usual brings more calls, but no more reraises.
    lowest = spot("Kh Td", "", [raise_to(200)], button=1)
    assert raising(keen, lowest) == pytest.approx(raising(keen, small))
    folds = [folding(SOMEONE, spot("Kh 7d", "", [raise_to(size)], button=1)) for size in (200, 250)]
    assert folds[0] < 0.7 * folds[1]


def test_the_big_blind_raises_more_after_a_call():
    assert raise_to(400) in Person(SOMEONE).decide(spot("Ah Ad", "", [CALL], button=1)).actions
    assert raise_to(300) in Person(SOMEONE).decide(spot("Ah Ad")).actions


@pytest.mark.parametrize("before, last, cheap", [
    ([raise_to(300), raise_to(700)], 1_200, 13), ([raise_to(300), raise_to(900)], 2_600, 13),
    ([raise_to(300), raise_to(900)], 6_000, 13),
    ([raise_to(300), raise_to(900), raise_to(2_000)], 5_000, 32),
    ([raise_to(200), raise_to(500), raise_to(1_000), raise_to(2_000)], 6_400, 32)])
def test_after_raising_a_raise_it_mostly_goes_on(before, last, cheap):
    # It raised with the best 30%, and a raise to `last` keeps this share of those, whatever they
    # are, but for a slight taste for the better ones.
    view = spot("Ah 9d", "", [*before, raise_to(last)], button=len(before) % 2 ^ 1)
    place = favourites(6.0, 6.0, 8.0)["A9o"]
    assert 0.1 < place < 0.25
    for stands in (0.25, 0.6):
        folds_more = (1 - stands) / (1 - Habits().stands)
        kept = min(1, (cheap * BIG_BLIND / last) ** (0.45 * folds_more))
        habits = replace(SOMEONE, reraises=0.3, stands=stands, mixes=0.1)
        assert folding(habits, view) == pytest.approx(
            1 - chance(_limit(kept, 0.4) - place / 0.3, 0.4))


def test_raises_again_with_the_same_hands_at_any_price():
    place = favourites(6.0, 6.0, 8.0)["AQo"]
    habits = replace(SOMEONE, reraises=0.5, all_in_with=place / 1.3)
    for price in (1_600, 2_500, 5_000):
        view = spot("Ah Qd", "", [raise_to(300), raise_to(900), raise_to(price)], button=1)
        assert raising(habits, view) == pytest.approx(0.5, abs=0.02)


def test_folds_a_raised_raise_like_real_people():
    """Against the counts of casual people with 60 to 160 big blinds, by the size of the raise."""
    rng, average, counts = Random(5), Kind(AVERAGE), np.zeros((3, 3))
    sizes = 1_750, 2_250, 3_250
    for number in range(16_000):
        if number % 10 == 0:
            person = average.meet(str(number))
        start = Hand.deal(rng, 0)
        start.act(raise_to(250))
        first = person.act(start.view(), rng)
        if first.kind != "raise":
            continue
        for row, size in enumerate(sizes):
            hand = Hand([*start.holes[0], *start.holes[1], *start.runout], 0, STACK)
            hand.act(raise_to(250))
            hand.act(first)
            hand.act(hand.view().raise_to(size))
            kind = person.act(hand.view(), rng).kind
            counts[row, ("fold", "call", "raise").index(kind)] += 1
    assert counts.sum() > 6_000
    assert counts / counts.sum(1, keepdims=True) == pytest.approx(
        np.array([[0.20, 0.62, 0.18], [0.29, 0.50, 0.22], [0.44, 0.29, 0.27]]), abs=0.08)


@pytest.mark.parametrize("bet, need", [
    (150, 0.3 - 0.1), (300, 0.3), (600, 0.3 + 0.1), (1_200, 0.3 + 0.27), (2_400, 0.3 + 0.3),
    (4_800, 0.3 + 0.3)])
def test_what_a_bet_of_each_size_takes(bet, need):
    # The pot is 600.
    habits = replace(SOMEONE, calls_with=0.3, fears_size=0.1, bluff_raises=0.0)
    made = feel(cards("9h 3h"), cards("Kc 9d 4s")).made
    assert folding(habits, facing_flop_bet("9h 3h", "Kc 9d 4s", bet)) == pytest.approx(
        fold_chance(made, need + SECOND))


def test_a_tiny_bet_is_not_called_with_everything():
    # A thirtieth of the pot scares no less than a sixteenth.
    habits = replace(SOMEONE, calls_with=0.5, fears_size=0.05, bluff_raises=0.0)
    view = spot("7h 6h", "Kc 9d 4s", [raise_to(1_500), CALL, raise_to(100)])
    made = feel(view.hole, view.board).made
    assert folding(habits, view) == pytest.approx(fold_chance(made, 0.5 - 3 * 0.05 + SECOND))


def test_no_single_bet_takes_more_than_two_pair():
    habits = replace(SOMEONE, calls_with=0.6, fears_size=0.2, bluff_raises=0.0)
    view = facing_flop_bet("Kh 9h", "Kc 9d 4s", 2_400)
    assert folding(habits, view) == pytest.approx(fold_chance(0.82, 0.77 + SECOND))


@pytest.mark.parametrize("raised_to, need", [
    (600, 0.5 - 0.05), (900, 0.5), (1_500, 0.5 + 0.05), (4_800, 0.5 + 0.05)])
def test_what_a_raise_of_each_size_takes(raised_to, need):
    # Seat 0 bets 300 into 600. To call a raise to 900 costs half the pot, and to 1,500 the pot.
    habits = replace(SOMEONE, calls_with=0.3, fears_size=0.1, fears_reraise=0.2, bluff_raises=0.0)
    board, made = "Kc 9d 4s", feel(cards("9h 3h"), cards("Kc 9d 4s")).made
    raised = spot("9h 3h", board, [raise_to(300), CALL, CHECK, raise_to(300),
                                   raise_to(raised_to)])
    price = raised.to_call / (raised.pot - raised.to_call)
    assert price == pytest.approx({600: 0.25, 900: 0.5, 1_500: 1.0, 4_800: 3.75}[raised_to])
    assert folding(habits, raised) == pytest.approx(fold_chance(made, need + SECOND))


def test_another_raise_scares_no_more_than_the_first():
    # Seat 0 bets 300, is raised to 900, raises to 2,100, and is raised again to 4,500.
    habits = replace(SOMEONE, fears_size=0.0, bluff_raises=0.0, calls_with=0.5, fears_reraise=0.1)
    bets = [raise_to(amount) for amount in (300, 900, 2_100, 4_500)]
    start = [raise_to(300), CALL, CHECK]
    first, second = (spot("Kh 3h", "Kc 9d 4s", [*start, *some]) for some in (bets[:2], bets))
    assert folding(habits, first) == pytest.approx(folding(habits, second))


def test_after_a_call_it_rarely_folds_to_a_raise():
    def facing(size, hole="Jh 8d"):
        return spot(hole, "", [CALL, raise_to(size)])

    habits = replace(SOMEONE, opens=0.2, limps=0.5, reraises=0.3, defends=AVERAGE.defends)
    assert folding(habits, facing(200)) < 0.001
    # It plays 60% of the hands. A raise to 500 keeps this share of those, whatever they are, but
    # for a slight taste for the better ones.
    kept = (230 / 500) ** (1.55 * 0.45)
    place = favourites(6.0, 6.0, 8.0)["J8o"]
    assert 0.3 < place < 0.6 and 0.5 < kept < 0.6
    mixed = replace(habits, mixes=0.1)
    for who, blur in ((mixed, 0.4), (habits, 0.08)):
        assert folding(who, facing(500)) == pytest.approx(
            1 - chance(_limit(kept, blur) - place / 0.6, blur))
    assert folding(mixed, facing(500, "Ah Kd")) < folding(mixed, facing(500)) < 0.7
    folds = [folding(replace(habits, defends=share), facing(500)) for share in (0.8, 0.6, 0.4)]
    assert folds == sorted(folds) and folds[0] < 0.5 * folds[2]
    # It only raises with the best, half as many as it would raise in the big blind.
    place = favourites(6.0, 6.0, 8.0)["AJo"]
    for reraises, chances in ((3 * place, 1), (2 * place, 0.5), (place, 0)):
        assert raising(replace(habits, reraises=reraises), facing(500, "Ah Jd")) == pytest.approx(
            chances, abs=0.03)


def test_after_a_call_it_never_folds_to_half_a_big_blind_more():
    # The opponent is all in for less than a full raise, so every hand that called goes on.
    habits = replace(SOMEONE, opens=0.2, limps=0.5)
    for hole in ("Ah Ad", "Jh 8d", "9h 4d"):
        view = spot(hole, "", [CALL, raise_to(150)], stack=150)
        assert view.to_call == 50 and folding(habits, view) < 1e-6


def test_a_draw_adds_nothing_to_a_good_pair():
    board = "Kc 9h 4h"
    made = feel(cards("Kh 3h"), cards(board)).made
    assert 0.6 < made < 0.65
    habits = replace(SOMEONE, chases=0.3, calls_with=0.75, fears_size=0.0, bluff_raises=0.0)
    view = facing_flop_bet("Kh 3h", board, 300)
    need = 0.75 + SECOND
    assert folding(habits, view) == pytest.approx(fold_chance(made, need, feels=0.4 + 0.3))
    assert folding(replace(habits, chases=0.1), view) == pytest.approx(fold_chance(made, need))


def test_a_draw_is_worth_less_with_one_card_to_come():
    habits = replace(SOMEONE, chases=0.5, calls_with=0.4, fears_later=0.0, bluff_raises=0.0)
    flop = facing_flop_bet("Qh 3h", "Kc 9h 4h", 300)
    turn = spot("Qh 3h", "Kc 9h 4h 2s", [raise_to(300), CALL, CHECK, CHECK,
                                         raise_to(300)])
    made = feel(cards("Qh 3h"), cards("Kc 9h 4h")).made
    for view, extra in ((flop, 0.5), (turn, 0.3)):
        assert folding(habits, view) == pytest.approx(
            fold_chance(made, 0.4 + SECOND, feels=made + extra))


def test_the_limit_for_betting_is_twice_as_blurred():
    view = spot("9h 3h", "Kc 9d 4s", [CALL, CHECK], button=1)
    made = feel(cards("9h 3h"), cards("Kc 9d 4s")).made
    assert raising(replace(SOMEONE, stabs=0.0, traps=0.0), view) == pytest.approx(
        chance(made - 0.58, 0.1))


def river_bet(hole, bet=300, button=0, board="Kc 9d 4s 2h Js"):
    """Seat 0 faces the first bet since the flop, which is on the river into a pot of 600."""
    checks = [CHECK] * (5 if button else 4)  # who has the button acts second
    return spot(hole, board, [raise_to(300), CALL, *checks, raise_to(bet)], button)


def test_the_limit_for_calling_is_more_blurred_before_the_river():
    habits = replace(SOMEONE, calls_with=0.5, fears_later=0.0, fears_size=0.0, bluff_raises=0.0,
                     wavers=0.2)
    checked = [raise_to(300), CALL, CHECK, CHECK, raise_to(300)]
    for view, blur in ((facing_flop_bet("4h 3h", "Kc 9d 4s", 300), 0.2),
                       (spot("4h 3h", "Kc 9d 4s 2h", checked), 0.2), (river_bet("4h 3h"), 0.05)):
        made = feel(view.hole, view.board).made
        assert folding(habits, view) == pytest.approx(
            fold_chance(made, 0.5 + SECOND, blur=blur))


def test_folds_a_hand_that_is_not_great_now_and_then():
    habits = replace(SOMEONE, calls_with=0.25, fears_later=0.0, fears_size=0.0, bluff_raises=0.0,
                     hunches=0.4)
    # A bet of half the pot or more gives reason enough to doubt a hand, and a smaller one less.
    for view, hunches in ((facing_flop_bet("Kh 3h", "Kc 9d 4s", 300), 0.2),
                          (river_bet("Kh 3h"), 0.4), (river_bet("Kh 3h", 900), 0.4),
                          (river_bet("Kh 3h", 150), 0.2), (river_bet("Kh 3h", 100), 0.4 / 3)):
        made = feel(view.hole, view.board).made
        chances = folding(habits, view)
        assert chances == pytest.approx(fold_chance(made, 0.25 + SECOND, hunches=hunches))
        assert chances == pytest.approx(hunches, abs=0.05)
        # Raising for the value is given up as often.
        keen = replace(habits, raises_with=0.2, flat_calls=0.0)
        assert raising(keen, view) == pytest.approx(1 - chances, abs=0.001)
    assert folding(habits, river_bet("9h 9s")) < 0.03


def test_nothing_never_calls_on_the_river():
    calls_all = replace(SOMEONE, calls_with=-0.3, fears_later=0.0, bluff_raises=0.0)
    assert folding(calls_all, facing_flop_bet("7h 3h", "Kc 9d 4s", 100)) < 0.01
    small = river_bet("7h 3h", 100)
    made = feel(small.hole, small.board).made
    assert made < 0.12
    assert folding(calls_all, small) == pytest.approx(fold_chance(made, 0.18))
    assert folding(calls_all, small) > 0.75
    # So it is still a hand to bluff with, even for someone who calls with everything else.
    free = spot("7h 3h", "Kc 9d 4s 2h Js", [raise_to(300), CALL, *[CHECK] * 5])
    bluffs = replace(calls_all, stabs=0.4, barrels=0.4, continues=0.4)
    assert raising(bluffs, free) == pytest.approx(0.4 * chance(0.18 - made), abs=0.015)


def test_goes_on_less_when_first_to_act():
    habits = replace(SOMEONE, calls_with=0.45, fears_later=0.0, fears_size=0.0, bluff_raises=0.0)
    first, second = river_bet("9h 3h", button=1), river_bet("9h 3h")
    made = feel(first.hole, first.board).made
    assert folding(habits, first) == pytest.approx(fold_chance(made, 0.45 + 0.035))
    assert folding(habits, second) == pytest.approx(fold_chance(made, 0.45 - 0.035))


def test_raises_less_when_first_to_act():
    habits = replace(SOMEONE, calls_with=0.0, raises_with=0.2, flat_calls=0.0, bluff_raises=0.0)
    start, board = [raise_to(300), CALL], "Kc 9d 4s 2h 7s"
    for street, share in enumerate((0.85, 0.7, 0.3)):
        actions = [*start, *[CHECK] * (2 * street + 1), raise_to(300)]
        for hole in ("Kh 3h", "9h 9s"):  # but great hands are raised all the same
            view = spot(hole, board[:8 + 3 * street], actions, button=1)
            great = chance(feel(view.hole, view.board).made - 0.76)
            assert raising(habits, view) == pytest.approx(share + (1 - share) * great, abs=0.001)
        # Raises without a hand are just as much rarer.
        bold = replace(habits, raises_with=1.5, bluff_raises=0.5)
        assert raising(bold, spot("8h 3c", board[:8 + 3 * street], actions, button=1)) == (
            pytest.approx(0.5 * (1, 0.6, 0.3)[street] * share, abs=0.01))


def test_bets_a_good_pair_more_when_little_can_go_wrong():
    habits = replace(SOMEONE, bets_with=0.6, stabs=0.0, barrels=0.0, continues=0.0, traps=0.0)
    raised, limped = [raise_to(300), CALL], [CALL, CHECK]
    checks, board = [CHECK, CHECK], "Kc 9d 4s 2h 7s"
    for street, actions, button, more in (
            (0, limped, 1, 0), (1, [*limped, *checks], 1, 0.06),  # nobody has shown strength
            (2, [*limped, *checks * 2], 1, 0.06),
            (1, [*raised, *checks, CHECK], 0, 0), (2, [*raised, *checks * 2, CHECK], 0, 0.06),
            (2, [CALL, *raised, *checks * 2], 1, 0)):
        view = spot("9h 3h", board[:8 + 3 * street], actions, button)
        made = feel(view.hole, view.board).made
        assert raising(habits, view) == pytest.approx(chance(made - 0.6 + more, 0.1))


def test_only_raises_hands_that_it_would_not_fold():
    habits = replace(SOMEONE, calls_with=0.5, raises_with=0.0, fears_size=0.0, bluff_raises=0.0)
    view = facing_flop_bet("9h 3h", "Kc 9d 4s", 300)
    made = feel(cards("9h 3h"), cards("Kc 9d 4s")).made
    going_on = 1 - fold_chance(made, 0.5 + SECOND)
    assert 0.3 < going_on < 0.7
    assert raising(habits, view) == pytest.approx(going_on, abs=1e-3)
    assert folding(habits, view) == pytest.approx(1 - going_on)


def test_a_raise_takes_half_as_much_more_to_raise_again():
    raised = spot("Kh 9h", "Kc 9d 4s", [raise_to(300), CALL, CHECK, raise_to(300),
                                        raise_to(900)])
    habits = replace(SOMEONE, raises_with=0.7, fears_reraise=0.24, calls_with=0.1,
                     flat_calls=0.0, bluff_raises=0.0)
    assert raising(habits, raised) == pytest.approx(chance(0.82 - 0.7 - 0.12), abs=1e-3)


def test_bluffs_more_with_a_draw():
    habits = replace(SOMEONE, stabs=0.3, bluff_raises=0.2, calls_with=0.9, chases=0.0)
    called, bet, board = [raise_to(300), CALL], raise_to(300), "Kc 9h 4h"
    for hole, draw in (("Qh 3h", 1.0), ("Qd 3c", 0.0)):
        assert feel(cards(hole), cards(board)).draw == draw
        stab = raising(habits, spot(hole, board + " 2s", [*called, CHECK, CHECK], button=1))
        raised = raising(habits, facing_flop_bet(hole, board, 300))
        assert stab == pytest.approx(0.3 * (1 + draw), abs=0.01)
        assert raised == pytest.approx(0.2 * (1 + draw), abs=0.01)
    checks = [*called, CHECK, CHECK]
    turn = spot("Qd 3c", board + " 2s", [*checks, bet])
    river = spot("Qd 3c", board + " 2s 7d", [*checks, CHECK, CHECK, bet])
    assert raising(habits, turn) == pytest.approx(0.2 * 0.6, abs=0.01)
    assert raising(habits, river) == pytest.approx(0.2 * 0.3, abs=0.01)


def test_goes_all_in_from_three_fifths_of_the_stack():
    # Both have 9,700 left after the raise before the flop.
    for amount, action in ((5_800, raise_to(5_800)), (5_850, raise_to(9_700))):
        habits = replace(SOMEONE, raise_times=amount / 1_000)
        decision = Person(habits).decide(facing_flop_bet("Kh 9h", "Kc 9d 4s", 1_000))
        assert [a for a in decision.actions if a.kind == "raise"] == [action]


def test_the_sizes_of_bets():
    def sizes(habits, hole, board="Kc 9d 4s", actions=(raise_to(300), CALL)):
        view = spot(hole, board, actions, button=1)
        decision = Person(habits).decide(view)
        chances = {a.raise_to: p for a, p in zip(decision.actions, decision.probabilities)
                   if a.kind == "raise"}
        return {size: p / sum(chances.values()) for size, p in chances.items()}

    # The pot is 600. Without a tell every hand bets the same way.
    assert sizes(SOMEONE, "Kh 9h") == pytest.approx({250: 0.25, 350: 0.5, 550: 0.25})
    assert sizes(SOMEONE, "7h 2h") == pytest.approx({250: 0.25, 350: 0.5, 550: 0.25})
    # With one, a hand below a pair bets like the hand that it wants to be taken for.
    liar = replace(SOMEONE, tell=1.0, acts_like=0.82)
    assert sizes(liar, "7h 2h") == pytest.approx(sizes(liar, "Kh 9h"))
    assert sizes(liar, "Kh 9h")[550] > 0.5 > 0.3 > sizes(liar, "4h 3h")[550]
    # Later bets are smaller for the pot and differ more. After a checked flop the pot is still 600.
    checked, later = [raise_to(300), CALL, CHECK, CHECK], "Kc 9d 4s 3s 8c"
    big = replace(SOMEONE, bet_size=1.0)
    for board, actions, apart in ((later[:11], checked, 0.7),
                                  (later, [*checked, CHECK, CHECK], 0.8)):
        assert sizes(big, "7h 2h", board, actions) == pytest.approx({
            50 * round(510 * math.exp(step * apart) / 50): weight
            for step, weight in ((-1, 0.25), (0, 0.5), (1, 0.25))})
    # The pot is 200 when both only called before the flop, and people bet more of that.
    assert list(sizes(replace(SOMEONE, bet_size=2.0), "7h 2h", actions=[CALL, CHECK])) == [
        350, 550, 850]


# Kinds of people


def test_the_same_name_is_the_same_person():
    for kind in PRACTICE.values():
        assert kind.meet("a").habits == kind.meet("a").habits != kind.meet("b").habits


def test_people_of_a_kind_vary_around_its_habits():
    habits = Habits(opens=0.3, limps=1.0, reraises=0.0)
    people = [habits.vary(Random(number)) for number in range(400)]
    assert sum(person.opens for person in people) / 400 == pytest.approx(0.3, abs=0.02)
    odds = [math.log(person.opens / (1 - person.opens)) for person in people]
    assert np.std(odds) == pytest.approx(0.5, abs=0.05)
    assert np.std([person.calls_with for person in people]) == pytest.approx(0.04, abs=0.004)
    # Shares differ in their odds, and other amounts by factors.
    hunches = [math.log(person.hunches / (1 - person.hunches)) for person in people]
    assert np.std(hunches) == pytest.approx(0.5, abs=0.05)
    assert np.std([math.log(person.wavers) for person in people]) == pytest.approx(0.15, abs=0.015)
    assert max(PRACTICE["open-book"].meet(str(number)).habits.tell for number in range(400)) < 1
    assert {(person.limps, person.reraises) for person in people} == {(1.0, 0.0)}
    for entry in fields(Habits):
        values = [getattr(person, entry.name) for person in people]
        assert entry.metadata["varies"] != SHARE or 0 <= min(values) <= max(values) <= 1
        assert len(set(values)) > 1 or entry.name in ("limps", "reraises")
    for same in (habits.vary(Random(1), 0), Kind(habits, variation=0).meet("anyone").habits):
        assert asdict(same) == pytest.approx(asdict(habits))


def test_known_play_is_the_play_with_every_hand():
    # Hands that feel the same share a group, so the group must give exactly the hand's own chances.
    person, rng = PRACTICE["maniac"].meet("a"), Random(3)
    known, streets = KnownPerson(person), set()
    for number in range(40):
        hand = Hand.deal(rng, number % 2)
        while not hand.finished:
            view = hand.view()
            streets.add(view.street)
            rest = [card for card in DECK if card not in view.board]
            for hole in [view.hole, *(tuple(rng.sample(rest, 2)) for _ in range(10))]:
                group = known.card_group(hole, view.board)
                assert known.decide_for(known.spot(view), group) == person.decide(
                    replace(view, hole=hole))
            hand.act(rng.choice([a for a in person.decide(view).actions if a != FOLD]))
    assert streets == {"preflop", "flop", "turn", "river"}


def test_an_attacker_may_bet_these_sizes():
    view = facing_flop_bet("Kh 9h", "Kc 9d 4s", 400)
    sizes = [action.raise_to for action in KnownPerson(Person()).spot(view).actions]
    assert sizes == [1_100, 1_800, 3_200, view.max_raise_to]
    all_in = facing_flop_bet("Kh 9h", "Kc 9d 4s", 9_700)
    assert KnownPerson(Person()).spot(all_in).actions == ()


def test_knowing_the_habits_wins():
    folder = Person(replace(AVERAGE, opens=0.02, limps=0.02, defends=0.02, reraises=0.02))
    won = [attack_hand(Attacker(KnownPerson(folder)), 1, number) for number in range(200)]
    assert sum(won) / 200 > 50


def test_kinds_have_the_habits_they_are_named_for():
    pair = facing_flop_bet("4h 3h", "Kc 9d 4s", 500)
    draw = facing_flop_bet("8h 7s", "9d 6c 2s", 900)
    air = spot("7h 2h", "Kc 9d 4s", [raise_to(300), CALL, CHECK])
    great = spot("Kh 9h", "Kc 9d 4s", [raise_to(300), CALL, CHECK])
    tiny, huge = facing_flop_bet("9h 3h", "Kc 9d 4s", 100), facing_flop_bet("Kh 3h", "Kc 9d 4s",
                                                                            1_000)
    folds = {name: folding(kind.habits, pair) for name, kind in PRACTICE.items()}
    assert max(folds, key=folds.get) == "nit" and min(folds, key=folds.get) == "station"
    assert folds["fit-or-fold"] > 0.55 > 0.45 > folding(AVERAGE, pair)
    bets = {name: raising(kind.habits, air) for name, kind in PRACTICE.items()}
    assert {"maniac", "one-shot"} == set(sorted(bets, key=bets.get)[-2:])
    chases = {name: folding(kind.habits, draw) for name, kind in PRACTICE.items()}
    assert min(chases, key=chases.get) == "chaser" and chases["chaser"] < 0.15
    for hole in ("8h 3h", "6h 5s"):  # it likes suited cards, and close ones
        start = spot(hole, "", [raise_to(250)], button=1)
        folds = {name: folding(kind.habits, start) for name, kind in PRACTICE.items()}
        assert min(folds, key=folds.get) == "chaser"
    cheapskate = PRACTICE["cheapskate"].habits
    assert folding(cheapskate, tiny) < 0.03
    assert folding(AVERAGE, huge) < 0.45 < 0.6 < folding(cheapskate, huge)
    for view in (great, facing_flop_bet("9h 9s", "Kc 9d 4s", 400)):
        raises = {name: raising(kind.habits, view) for name, kind in PRACTICE.items()}
        assert min(raises, key=raises.get) == "slow-player"
    assert raises["slow-player"] < 0.5 < 0.7 < min(
        chance for name, chance in raises.items() if name != "slow-player")
    tells = {name: average_bet(kind.habits, "Kh 9h") / average_bet(kind.habits, "4h 3h")
             for name, kind in PRACTICE.items()}
    assert max(tells, key=tells.get) == "open-book"
    assert tells["open-book"] > 1.1 * sorted(tells.values())[-2]


def test_the_average_person_plays_like_real_ones():
    """How often each thing happens, against the counts of real people in WEAK-PLAYERS.md."""
    counts, rng, average = {}, Random(5), Kind(AVERAGE)

    def count(what, happened):
        times, chances = counts.get(what, (0, 0))
        counts[what] = times + happened, chances + 1

    for number in range(48_000):
        if number % 25 == 0:
            people = [average.meet(f"{number}-{seat}") for seat in (0, 1)]
        hand, called = Hand.deal(rng, number % 2), None
        while not hand.finished:
            view = hand.view()
            action = people[hand.actor].act(view, rng)
            now = [event.action.kind for event in view.history
                   if getattr(event, "street", "") == view.street and hasattr(event, "action")]
            if view.street == "preflop" and not now:
                count("opens", action.kind == "raise")
            elif now == ["call", "raise"] and view.street == "preflop":
                count("folds after calling", action == FOLD)
            elif view.street == "preflop" and now == ["raise"]:
                count("folds to it", action == FOLD)
                count("reraises", action.kind == "raise")
            elif view.street != "preflop" and not view.to_call:
                last, earlier = None, STREETS[STREETS.index(view.street) - 1]
                for event in view.history:
                    if event.street != view.street and hasattr(event, "action") and (
                            event.action.kind == "raise"):
                        last = event
                if last is None or last.seat != view.seat:
                    waits = last and last.street == earlier and view.seat != view.button
                    count("bets into the last bettor" if waits else "bets otherwise",
                          action.kind == "raise")
                else:
                    count(f"bets the {view.street} as the last bettor", action.kind == "raise")
            elif view.street != "preflop" and now.count("raise") == 1 and view.to_call:
                count(f"folds on the {view.street}", action == FOLD)
                before = [event for event in view.history if hasattr(event, "action")
                          and event.street == STREETS[STREETS.index(view.street) - 1]]
                calls = before[-1].action.kind == "call" and before[-1].seat == view.seat
                if view.street != "flop" and (calls or before[-1].action.kind == "check"):
                    count(f"folds on the {view.street} after {'calling' if calls else 'checks'}",
                          action == FOLD)
                if view.street == "river" and action.kind == "call":
                    called = view.seat
            elif view.street != "preflop" and now.count("raise") > 1:
                count("folds to a raise", action == FOLD)
            hand.act(action)
        if called is not None:
            count("wins when called on the river", hand.winnings()[called] < 0)
    rates = {what: times / chances for what, (times, chances) in counts.items()}
    assert rates == pytest.approx({
        "opens": 0.56, "folds to it": 0.44, "reraises": 0.14, "folds on the flop": 0.45,
        "folds on the turn": 0.42, "folds on the river": 0.52, "folds to a raise": 0.39,
        "folds after calling": 0.33, "bets into the last bettor": 0.12, "bets otherwise": 0.34,
        "bets the flop as the last bettor": 0.63, "bets the turn as the last bettor": 0.49,
        "bets the river as the last bettor": 0.47, "folds on the turn after checks": 0.50,
        "folds on the turn after calling": 0.33, "folds on the river after checks": 0.59,
        "folds on the river after calling": 0.44, "wins when called on the river": 0.64}, abs=0.07)


def test_a_session_with_a_person(stub_strategy):
    first, again = (play_session(lambda: GtoBot(stub_strategy),
                                 lambda: PRACTICE["station"].meet("a"), 10, 1, 0) for _ in range(2))
    assert first.tolist() == again.tolist()

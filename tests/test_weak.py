from dataclasses import fields, replace
from random import Random

import pytest

from pokerbot.attack import Attacker, attack_hand
from pokerbot.cards import DECK
from pokerbot.opponents import GtoBot
from pokerbot.sessions import play_session
from pokerbot.table import CALL, FOLD, Action, Hand
from pokerbot.weak import (
    AVERAGE, FLUSH, FULL_HOUSE, NOTHING, ON_THE_BOARD, PRACTICE, SHARE, Habits, Kind, Person,
    KnownPerson, favourites, feel)
from pokerbot.weak_final import FINAL, Moody

EVERYONE = PRACTICE | FINAL


def cards(text):
    return tuple(text.split())


def spot(hole, board="", actions=(), button=0, theirs="2c 2d"):
    """Seat 0's view with `hole`, after `actions` of both players."""
    used = cards(hole) + cards(theirs) + cards(board)
    rest = [card for card in cards("3c 4d 8h 9s Jc Qd 5h 6s Tc Kd") if card not in used]
    hand = Hand([*used, *rest], button)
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
    order = ["7h 2h", "Ah 3h", "2h 2s", "4h 3h", "9h 3h", "Kh 3h", "Kh Qh", "Ah As", "Kh 9h",
             "4h 4c", "9h 9s", "Kh Ks"]
    values = [feel(cards(hole), board).made for hole in order]
    assert values == sorted(values)
    assert values[0] < 0.2 < values[1] < 0.35 < values[2] and values[4] < 0.55 < values[5]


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
    places = favourites(1.5, 2.0)
    assert len(places) == 169 and 0 < min(places.values()) and max(places.values()) < 1
    assert max(places, key=places.get) in ("32o", "42o", "52o", "62o", "72o")
    assert places["AA"] < places["KK"] < places["AKs"] < places["AKo"] < places["T9o"]
    ways = {name: 6 if len(name) == 2 else 4 if name[2] == "s" else 12 for name in places}
    assert sum(places[name] * ways[name] for name in places) / 1326 == pytest.approx(0.5)
    assert favourites(1.5, 6.0)["75s"] < places["75s"]
    assert favourites(6.0, 2.0)["A2o"] < places["A2o"]


# What people do


@pytest.mark.parametrize("name", EVERYONE)
def test_every_choice_is_legal_and_never_folds_for_free(name):
    rng, streets = Random(name), set()
    for number in range(150):
        person = EVERYONE[name].meet(f"{name}-{number}")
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


def test_act_follows_the_chances():
    view = facing_flop_bet("9h 3h", "Kc 9d 4s", 400)
    person, rng = Person(replace(AVERAGE, calls_with=0.5)), Random(1)
    decision = person.decide(view)
    assert 0.2 < decision.probability(FOLD) < 0.8
    folds = sum(person.act(view, rng) == FOLD for _ in range(4000)) / 4000
    assert folds == pytest.approx(decision.probability(FOLD), abs=0.03)


def test_first_action_before_the_flop():
    picky = replace(AVERAGE, opens=0.2, limps=0.4)
    assert raising(picky, spot("Ah Ad")) > 0.98
    limped = Person(picky).decide(spot("Jh 8d"))
    assert limped.probability(CALL) > 0.6 > raising(picky, spot("Jh 8d"))
    assert folding(picky, spot("7h 3d")) > 0.98
    assert folding(replace(picky, limps=0.0), spot("Jh 8d")) > 0.9
    big = Person(replace(picky, open_size=4.0)).decide(spot("Ah Ad"))
    assert raise_to(400) in big.actions


def test_facing_raises_before_the_flop():
    small, large = (spot("Jh 7d", "", [raise_to(size)], button=1) for size in (250, 2_000))
    assert folding(AVERAGE, small) < 0.5 < folding(AVERAGE, large)
    assert folding(replace(AVERAGE, fears_raises=0.05), large) < folding(AVERAGE, large)
    assert folding(replace(AVERAGE, defends=0.2), small) > 0.95
    assert raising(replace(AVERAGE, reraises=0.4), spot("Ah 9d", "", [raise_to(250)], button=1)) > (
        10 * raising(AVERAGE, spot("Ah 9d", "", [raise_to(250)], button=1)))
    again = spot("Jh 7d", "", [raise_to(300), raise_to(900)])
    assert folding(replace(AVERAGE, stands=0.7), again) < 0.1 < 0.9 < folding(AVERAGE, again)
    assert raising(AVERAGE, spot("Ah Ad", "", [raise_to(300), raise_to(900)])) > 0.5


def test_big_blind_may_raise_after_a_call():
    view = spot("Ah Ad", "", [CALL], button=1)
    assert raising(AVERAGE, view) > 0.9 and raising(replace(AVERAGE, raises_limps=0.0), view) == 0


def test_calling_after_the_flop():
    board = "Kc 9d 4s"
    pair = facing_flop_bet("4h 3h", board, 400)
    assert folding(replace(AVERAGE, calls_with=0.2), pair) < 0.05
    assert folding(replace(AVERAGE, calls_with=0.6), pair) > 0.95
    cheap, dear = (facing_flop_bet("9h 3h", board, bet) for bet in (150, 1_800))
    scared = replace(AVERAGE, calls_with=0.4, fears_size=0.15)
    assert folding(scared, cheap) < 0.05 < 0.6 < folding(scared, dear)
    assert folding(replace(scared, fears_size=0.0), cheap) == pytest.approx(
        folding(replace(scared, fears_size=0.0), dear))
    draw = facing_flop_bet("8h 7s", "9d 6c 2s", 600)
    assert folding(replace(AVERAGE, chases=0.8), draw) < 0.01
    assert folding(replace(AVERAGE, chases=0.0), draw) > 0.8


def test_later_streets_and_reraises_need_more():
    calls = [raise_to(300), CALL, Action("check"), Action("check")]
    river = spot("4h 3h", "Kc 9d 4s 2h Js", [*calls, *calls[2:], raise_to(300)])
    afraid = replace(AVERAGE, calls_with=0.33, fears_later=0.1)
    assert folding(afraid, facing_flop_bet("4h 3h", "Kc 9d 4s", 300)) < 0.5 < folding(afraid, river)
    # The flop is checked to seat 0, who bets and is raised.
    raised = spot("Kh 3h", "Kc 9d 4s", [raise_to(300), CALL, Action("check"), raise_to(300),
                                        raise_to(1_000)])
    assert folding(replace(AVERAGE, fears_reraise=0.6), raised) > 0.9
    assert folding(replace(AVERAGE, fears_reraise=0.0), raised) < 0.1


def test_betting_after_the_flop():
    free = [raise_to(300), CALL, Action("check")]  # seat 0 raised before the flop
    strong, weak = (spot(hole, "Kc 9d 4s", free) for hole in ("Kh 9h", "7h 2h"))
    assert raising(replace(AVERAGE, traps=0.01), strong) > 0.95
    assert raising(replace(AVERAGE, traps=0.9), strong) < 0.4
    assert raising(replace(AVERAGE, continues=0.9), weak) == pytest.approx(0.9, abs=0.02)
    # Seat 0 did not raise before this flop, so another habit decides.
    called = spot("7h 2h", "Kc 9d 4s", [raise_to(300), CALL], button=1)
    assert raising(replace(AVERAGE, continues=0.9, stabs=0.1), called) == pytest.approx(
        0.1, abs=0.02)
    turn = spot("7h 2h", "Kc 9d 4s 3s", [*free, raise_to(300), CALL, Action("check")])
    assert raising(replace(AVERAGE, continues=0.9, barrels=0.3), turn) == pytest.approx(
        0.3, abs=0.02)
    river = spot("7h 2h", "Kc 9d 4s 3s Js", [*free, raise_to(300), CALL, *[Action("check")] * 3])
    assert raising(replace(AVERAGE, barrels=0.2, stabs=0.2, river_bluffs=3.0), river) > 0.5


def test_a_middling_hand_checks():
    free = [raise_to(300), CALL, Action("check")]
    assert raising(replace(AVERAGE, continues=0.9), spot("9h 3h", "Kc 9d 4s", free)) < 0.25


def test_raising_a_bet():
    good, poor = (facing_flop_bet(hole, "Kc 9d 4s", 400) for hole in ("Kh 9h", "7h 2h"))
    assert raising(replace(AVERAGE, raises_with=0.7), good) > 0.7
    assert raising(replace(AVERAGE, raises_with=1.1), good) < 0.05
    assert raising(replace(AVERAGE, bluff_raises=0.3), poor) == pytest.approx(0.3, abs=0.02)
    decision = Person(replace(AVERAGE, raise_times=2.0)).decide(good)
    assert raise_to(800) in decision.actions


def test_a_tell_shows_in_the_size():
    free = [raise_to(300), CALL, Action("check")]

    def average_bet(habits, hole):
        decision = Person(habits).decide(spot(hole, "Kc 9d 4s", free))
        bets = [(a.raise_to, p) for a, p in zip(decision.actions, decision.probabilities)
                if a.kind == "raise"]
        return sum(size * p for size, p in bets) / sum(p for _, p in bets)

    for tell, bigger in ((0.8, "Kh 9h"), (-0.8, "7h 2h")):
        smaller = {"Kh 9h": "7h 2h", "7h 2h": "Kh 9h"}[bigger]
        habits = replace(AVERAGE, tell=tell)
        assert average_bet(habits, bigger) > 1.2 * average_bet(habits, smaller)
    assert average_bet(AVERAGE, "Kh 9h") == pytest.approx(average_bet(AVERAGE, "7h 2h"))


def test_goes_all_in_when_most_of_the_stack_would_be_in():
    view = facing_flop_bet("Kh 9h", "Kc 9d 4s", 4_000)
    assert [a for a in Person(AVERAGE).decide(view).actions if a.kind == "raise"] == [
        raise_to(view.max_raise_to)]


def test_calls_with_its_raising_hands_when_it_cannot_raise():
    view = facing_flop_bet("Kh 9h", "Kc 9d 4s", 9_700)
    assert not view.can_raise
    decision = Person(replace(AVERAGE, raises_with=0.5)).decide(view)
    assert set(decision.actions) == {FOLD, CALL} and decision.probability(CALL) > 0.9


# Kinds of people


def test_the_same_name_is_the_same_person():
    for kind in EVERYONE.values():
        assert kind.meet("a").habits == kind.meet("a").habits != kind.meet("b").habits


def test_people_of_a_kind_vary_around_its_habits():
    habits = Habits(opens=0.3, limps=1.0, reraises=0.0)
    people = [habits.vary(Random(number)) for number in range(400)]
    assert sum(person.opens for person in people) / 400 == pytest.approx(0.3, abs=0.02)
    assert min(person.opens for person in people) < 0.22 < 0.38 < max(p.opens for p in people)
    assert {(person.limps, person.reraises) for person in people} == {(1.0, 0.0)}
    for entry in fields(Habits):
        values = [getattr(person, entry.name) for person in people]
        assert entry.metadata["varies"] != SHARE or 0 <= min(values) <= max(values) <= 1
        assert len(set(values)) > 1 or entry.name in ("limps", "reraises")
    assert habits.vary(Random(1), 0) == habits
    assert Kind(habits, variation=0).meet("anyone").habits == habits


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
    folder = Person(replace(AVERAGE, opens=0.02, limps=0.02, defends=0.02))
    won = [attack_hand(Attacker(KnownPerson(folder)), 1, number) for number in range(40)]
    assert sum(won) / 40 > 50


def test_no_player_is_in_both_sets():
    assert not PRACTICE.keys() & FINAL.keys()
    assert len({kind.habits for kind in EVERYONE.values()}) == len(EVERYONE)
    assert all(name == f"final-{number}" for number, name in enumerate(FINAL, 1))


def test_kinds_have_the_habits_they_are_named_for():
    pair = facing_flop_bet("4h 3h", "Kc 9d 4s", 500)
    draw = facing_flop_bet("8h 7s", "9d 6c 2s", 900)
    air = spot("7h 2h", "Kc 9d 4s", [raise_to(300), CALL, Action("check")])
    great = spot("Kh 9h", "Kc 9d 4s", [raise_to(300), CALL, Action("check")])
    huge, tiny = (facing_flop_bet("9h 3h", "Kc 9d 4s", bet) for bet in (2_000, 150))
    folds = {name: folding(kind.habits, pair) for name, kind in PRACTICE.items()}
    assert max(folds, key=folds.get) == "nit" and min(folds, key=folds.get) == "station"
    assert folds["fit-or-fold"] > 0.6
    bets = {name: raising(kind.habits, air) for name, kind in PRACTICE.items()}
    assert {"maniac", "one-shot"} == set(sorted(bets, key=bets.get)[-2:])
    chases = {name: folding(kind.habits, draw) for name, kind in PRACTICE.items()}
    assert min(chases, key=chases.get) == "chaser"
    cheapskate = PRACTICE["cheapskate"].habits
    assert folding(cheapskate, tiny) < 0.01
    assert folding(AVERAGE, huge) < 0.5 < folding(cheapskate, huge)
    assert min(PRACTICE, key=lambda name: raising(PRACTICE[name].habits, great)) == "slow-player"


def test_a_moody_player_changes_for_a_stretch_of_hands():
    calm, wild = AVERAGE, replace(AVERAGE, opens=0.9)
    bot, moods = Moody(calm, wild, every=10, lasts=3, first=4), []
    for _ in range(26):
        bot.new_hand()
        moods.append(bot.habits is wild)
    assert [number for number, mood in enumerate(moods) if mood] == [4, 5, 6, 14, 15, 16, 24, 25]


def test_moods_only_depend_on_the_number_of_hands():
    # Both sides of a deal must meet the player in the same mood.
    name = next(name for name, kind in FINAL.items() if isinstance(kind.meet("a"), Moody))
    twins, seen = [FINAL[name].meet("a") for _ in range(2)], []
    for bot in twins:
        rows = []
        for _ in range(200):
            bot.new_hand()
            rows.append(bot.habits)
        seen.append(rows)
    assert seen[0] == seen[1] and len(set(seen[0])) == 2


def test_a_session_with_a_person(stub_strategy):
    first, again = (play_session(lambda: GtoBot(stub_strategy),
                                 lambda: PRACTICE["station"].meet("a"), 10, 1, 0) for _ in range(2))
    assert first.tolist() == again.tolist()

"""The strategy that works out the later streets while playing."""

from dataclasses import replace
from random import Random

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot.game.boards import combo_index
from pokerbot.game.cards import COMBOS
from pokerbot.game.table import CALL, CHECK, FOLD, STACK, Action, BoardDealt, Hand
from pokerbot.measuring.attack import Attacker, attack_hand
from pokerbot.measuring.match import play_match
from pokerbot.opponents.scripted import OPPONENTS
from pokerbot.solving.betting import CALL_MOVE, FOLD_MOVE, Sizes
from pokerbot.solving.search import SearchStrategy, Settings, closest_action, _split, views
from pokerbot.solving.solver import Solution
from pokerbot.strategies.bot import GtoBot
from pokerbot.strategies.stacks import AnyStack

QUICK = Settings(turn=Sizes((1.0,), (), 1), river_on_turn=Sizes((), (), 0),
                 river=Sizes((1.0,), (), 1), turn_rounds=16, turn_cards=12, river_rounds=30)
FROM_FLOP = replace(QUICK, first_street="flop", flop=Sizes((1.0,), (), 1),
                    turn_on_flop=Sizes((1.0,), (), 1), river_on_flop=Sizes((), (), 0),
                    flop_rounds=14)
CARDS = ("Ac", "Kc", "7d", "7s", "Ah", "9c", "4d", "2h", "Js")


@pytest.fixture
def strategy():
    return SearchStrategy(StubStrategy(), QUICK)


@pytest.fixture
def from_flop():
    return SearchStrategy(StubStrategy(), FROM_FLOP)


def play(*actions, cards=CARDS, button=0, stack=STACK):
    hand = Hand(cards, button, stack)
    for action in actions:
        hand.act(action)
    return hand


def raise_to(amount):
    return Action("raise", amount)


TO_FLOP = (raise_to(300), CALL)
TO_TURN = (*TO_FLOP, CHECK, CHECK)  # 300 each, and seat 1 acts first
TO_RIVER = (*TO_TURN, CHECK, CHECK)


def test_before_the_turn_it_is_the_stored_strategy(strategy):
    for hand in (play(), play(raise_to(300)), play(raise_to(300), CALL)):
        view = hand.view()
        assert strategy.decide(view) == strategy.base.decide(view)
        assert strategy.card_group(view.hole, view.board) == strategy.base.card_group(
            view.hole, view.board)
    assert strategy.checksums() == strategy.base.checksums()


@pytest.mark.parametrize("actions", [TO_TURN, TO_RIVER, (*TO_TURN, raise_to(600)),
                                     (*TO_TURN, raise_to(9700))])
def test_solved_decisions_are_legal_probabilities(strategy, actions):
    hand = play(*actions)
    view = hand.view()
    decision = strategy.decide(view)
    assert decision.source == "solved"
    assert sum(decision.probabilities) == pytest.approx(1)
    assert decision.actions == strategy.spot(view).actions
    for action in decision.actions:
        play(*actions).act(action)  # raises an error if it is not legal


def test_the_same_situation_gets_the_same_answer_whatever_the_cards(strategy):
    view = play(*TO_TURN).view()
    other_cards = play(*TO_TURN, cards=("3c", "3d", "Qh", "Qs", *CARDS[4:])).view()
    fresh = SearchStrategy(StubStrategy(), QUICK)
    for hole in (("7d", "7s"), ("Qh", "Qs")):
        answers = [s.decide_for(s.spot(v), s.card_group(hole, v.board))
                   for s, v in ((strategy, view), (fresh, other_cards))]
        assert answers[0].probabilities == answers[1].probabilities
        assert strategy.decide(replace(view, hole=hole)) == answers[0]


def test_the_menu_does_not_need_a_solution(strategy, monkeypatch):
    monkeypatch.setattr("pokerbot.solving.search.Solution", None)
    assert strategy.spot(play(*TO_TURN).view()).actions == (CHECK, raise_to(600), raise_to(9700))


def test_the_nuts_are_never_folded_and_nothing_is_called_with_nothing(strategy):
    view = play(*TO_RIVER, raise_to(9700)).view()
    straight, nothing = (strategy.decide(replace(view, hole=hole)).probability(FOLD)
                         for hole in (("5c", "3s"), ("6c", "3c")))
    assert straight < 0.01 and nothing > 0.99


# Which hands the players can have.

def test_hands_are_weighed_by_the_stored_strategys_chances(strategy):
    start = play(*TO_TURN).history
    ranges = strategy.ranges(0, 0, STACK, tuple(start))
    strong, weak = combo_index(("Kd", "Ks")), combo_index(("3c", "8d"))
    # Seat 0, the bot: a raise, then a check. The stub raises 0.5 and 0.1 of the time. When it is
    # free to check it does so with the chances of folding and calling together.
    assert ranges[0, strong] / ranges[0, weak] == pytest.approx((0.5 * 0.5) / (0.1 * 0.9))
    # Seat 1: a call and a check, with one action in ten at random.
    call = (0.9 * 0.5 + 0.1 / 3) / (0.9 * 0.4 + 0.1 / 3)
    check = (0.9 * 0.5 + 0.1 / 3) / (0.9 * 0.9 + 0.1 / 3)
    assert ranges[1, strong] / ranges[1, weak] == pytest.approx(call * check)
    # From the other seat, seat 0 is the one who may surprise.
    assert strategy.ranges(1, 0, STACK, tuple(start))[1, strong] != pytest.approx(ranges[1, strong])


def test_hands_with_a_board_card_are_ruled_out(strategy):
    for actions in (TO_TURN, TO_RIVER):
        hand = play(*actions)
        start = tuple(hand.history)
        assert isinstance(start[-1], BoardDealt)
        ranges = strategy.ranges(0, 0, STACK, start)
        used = np.array([bool(set(hole) & set(hand.board)) for hole in COMBOS])
        assert not ranges[:, used].any()
        assert (ranges[1, ~used] > 0).all()  # the other player may always surprise


def test_river_hands_are_weighed_by_the_turns_solution(strategy):
    turn = play(*TO_TURN)
    river = play(*TO_TURN, raise_to(600), CALL)
    before = strategy.ranges(1, 0, STACK, tuple(turn.history))
    after = strategy.ranges(1, 0, STACK, tuple(river.history))
    a, b = combo_index(("As", "Ad")), combo_index(("8c", "8d"))
    bet = [strategy.decide(replace(turn.view(), hole=COMBOS[i])).probability(raise_to(600))
           for i in (a, b)]
    assert min(bet) > 0
    assert after[1, a] / after[1, b] == pytest.approx(
        before[1, a] * bet[0] / (before[1, b] * bet[1]))


# Bets that were not considered.

def test_an_unknown_bet_is_added_and_solved(strategy):
    hand = play(*TO_TURN, raise_to(777))
    decision = strategy.decide(hand.view())
    assert decision.source == "solved" and FOLD in decision.actions
    hand.act(CALL)
    assert hand.street == "river"
    assert strategy.decide(hand.view()).source == "solved"


def test_the_bots_earlier_play_stays_fixed_after_an_unknown_bet(strategy):
    # Seat 1 is the bot. It checks, and seat 0 makes an unknown bet.
    first, later = play(*TO_TURN), play(*TO_TURN, CHECK, raise_to(777))
    decision = strategy.decide(first.view())
    strategy.decide(later.view())
    start, extra = tuple(first.history), (((CALL_MOVE,), 0, 777),)
    solution = strategy._solve(1, 0, STACK, start, extra)
    assert 777 in solution.node((CALL_MOVE,)).moves
    kept = solution.strategy(())[combo_index(first.view().hole)]
    assert kept.tolist() == list(decision.probabilities)


def test_the_other_players_earlier_play_is_worked_out_again(strategy):
    # Seat 1, the other player, checks and faces a bet from seat 0, the bot. Then seat 1 makes
    # an unknown raise.
    hand = play(*TO_TURN, CHECK, raise_to(600), raise_to(2222))
    start, _ = _split(hand.history)
    path = (CALL_MOVE, 600)
    solution = strategy._solve(0, 0, STACK, start, ((path, 1, 2222),))
    assert set(solution._locks) == {(CALL_MOVE,)}  # the bot's bet, and not seat 1's check
    before = strategy._solve(0, 0, STACK, start, ())
    assert (solution.strategy((CALL_MOVE,)) == before.strategy((CALL_MOVE,))).all()


def test_solving_uses_the_hands_as_the_bots_seat_sees_them(strategy, monkeypatch):
    seen = []

    def record(board, root, ranges, *rest, **more):
        seen.append(ranges)
        return Solution(board, root, ranges, *rest, **more)

    monkeypatch.setattr("pokerbot.solving.search.Solution", record)
    view = play(*TO_TURN).view()
    strategy.decide(view)
    start, _ = _split(view.history)
    assert (seen[0] == strategy.ranges(view.seat, 0, STACK, start)).all()
    assert (seen[0] != strategy.ranges(1 - view.seat, 0, STACK, start)).any()


def test_each_street_has_its_own_sizes():
    settings = replace(QUICK, turn=Sizes((0.5,), (), 1), river=Sizes((0.9,), (), 1),
                       river_on_turn=Sizes((0.7,), (), 1))
    strategy = SearchStrategy(StubStrategy(), settings)
    raises = [strategy.spot(play(*moves).view()).actions[1] for moves in (TO_TURN, TO_RIVER)]
    assert raises == [raise_to(300), raise_to(540)]
    start, _ = _split(play(*TO_TURN).history)
    ending = strategy._root(1, 0, STACK, start, ()).children[0].children[0]
    assert ending.river.moves == (CALL_MOVE, 420, 9700)


def test_an_unknown_bet_by_the_bot_itself_is_accepted(strategy):
    hand = play(*TO_TURN, raise_to(777), raise_to(3000))
    assert strategy.decide(hand.view()).source == "solved"


def test_the_closest_known_size_stands_in_before_the_turn():
    actions = (FOLD, CALL, raise_to(300), raise_to(900))
    assert closest_action(actions, CALL) == CALL
    assert closest_action(actions, raise_to(400)) == raise_to(300)
    assert closest_action(actions, raise_to(600)) == raise_to(900)
    assert closest_action((FOLD, CALL), raise_to(600)) is None


def test_replaying_shows_each_decision():
    hand = play(*TO_RIVER)
    seen = list(views(0, STACK, tuple(hand.history)))
    assert [action for _, action in seen] == list(TO_RIVER)
    assert [view.seat for view, _ in seen] == [0, 1, 1, 0, 1, 0]
    assert seen[-1][0].board == CARDS[4:8]


# Solving from the flop.

def test_the_flop_is_only_solved_when_asked_for(strategy, from_flop):
    view = play(*TO_FLOP).view()
    assert strategy.decide(view) == strategy.base.decide(view)
    decision = from_flop.decide(view)
    assert decision.source == "solved" and decision.actions == (CHECK, raise_to(600), raise_to(9700))
    assert from_flop.card_group(view.hole, view.board) == combo_index(view.hole)
    before = play(raise_to(300)).view()
    assert from_flop.decide(before) == from_flop.base.decide(before)
    assert from_flop.card_group(before.hole, ()) == from_flop.base.card_group(before.hole, ())


@pytest.mark.parametrize("actions", [TO_FLOP, (*TO_FLOP, raise_to(600)), (*TO_FLOP, raise_to(777)),
                                     (*TO_FLOP, CHECK, raise_to(9700)), TO_TURN,
                                     (*TO_FLOP, raise_to(777), CALL, CHECK), TO_RIVER])
def test_every_street_from_the_flop_on_is_solved(from_flop, actions):
    view = play(*actions).view()
    decision = from_flop.decide(view)
    assert decision.source == "solved" and sum(decision.probabilities) == pytest.approx(1)
    for action in decision.actions:
        play(*actions).act(action)  # raises an error if it is not legal


def test_turn_hands_are_weighed_by_the_flops_solution(from_flop):
    flop = play(*TO_FLOP)
    turn = play(*TO_FLOP, raise_to(600), CALL)
    before = from_flop.ranges(1, 0, STACK, tuple(flop.history))
    after = from_flop.ranges(1, 0, STACK, tuple(turn.history))
    a, b = combo_index(("As", "Ad")), combo_index(("8c", "8d"))
    bet = [from_flop.decide(replace(flop.view(), hole=COMBOS[i])).probability(raise_to(600))
           for i in (a, b)]
    assert min(bet) > 0
    assert after[1, a] / after[1, b] == pytest.approx(
        before[1, a] * bet[0] / (before[1, b] * bet[1]))
    assert before.sum() > 0 and not after[:, combo_index(("4d", "Qs"))].any()  # the turn card


def test_the_flop_has_its_own_sizes_for_each_street():
    settings = replace(FROM_FLOP, flop=Sizes((0.5,), (), 1), turn_on_flop=Sizes((0.7,), (), 1),
                       river_on_flop=Sizes((0.9,), (), 1))
    strategy = SearchStrategy(StubStrategy(), settings)
    hand = play(*TO_FLOP)
    assert strategy.spot(hand.view()).actions[1] == raise_to(300)
    start, _ = _split(hand.history)
    turn = strategy._root(1, 0, STACK, start, ()).children[0].children[0].river
    assert turn.moves[1] == 420 and turn.children[0].children[0].river.moves[1] == 540


def test_the_usual_sizes_on_the_flop():
    strategy = SearchStrategy(StubStrategy(), Settings(first_street="flop"))
    root = strategy._root(1, 0, STACK, _split(play(*TO_FLOP).history)[0], ())  # the pot is 600
    assert root.moves == (CALL_MOVE, 198, 450)
    check, small, large = root.children
    assert small.moves == (FOLD_MOVE, CALL_MOVE, 198 + 996)
    # All in comes in once it is at most four pots, and is the only third raise.
    assert small.children[2].moves == (FOLD_MOVE, CALL_MOVE, 9700)
    # Later there is one bet, no raise, and all in under the same rule.
    turn = check.children[0].river
    river = turn.children[0].children[0].river
    for street in (turn, river):
        assert street.moves == (CALL_MOVE, 450)
        assert street.children[1].moves == (FOLD_MOVE, CALL_MOVE)
    assert small.children[2].children[1].river.moves == (CALL_MOVE, 2241, 10000 - 1494)


def test_the_bots_earlier_flop_play_stays_fixed_after_an_unknown_bet(from_flop):
    # Seat 1 is the bot. It checks, and seat 0 makes an unknown bet.
    first, later = play(*TO_FLOP), play(*TO_FLOP, CHECK, raise_to(777))
    decision = from_flop.decide(first.view())
    from_flop.decide(later.view())
    solution = from_flop._solve(1, 0, STACK, tuple(first.history),
                                (((CALL_MOVE,), 0, 777),))
    assert 777 in solution.node((CALL_MOVE,)).moves
    kept = solution.strategy(())[combo_index(first.view().hole)]
    assert kept.tolist() == list(decision.probabilities)


def test_a_whole_match_from_the_flop_runs(from_flop):
    played = play_match(GtoBot(from_flop), OPPONENTS["maniac"](), deals=3, seed=3)
    assert ("flop", "solved") in played.sources
    assert {source for street, source in played.sources if street != "preflop"} == {"solved"}


def test_the_attacker_can_measure_it_from_the_flop(from_flop):
    again = SearchStrategy(StubStrategy(), FROM_FLOP)
    results = [[attack_hand(Attacker(strategy, "flop"), 1, i) for i in range(4)]
               for strategy in (from_flop, again)]
    assert results[0] == results[1] and np.isfinite(results).all()


# Shorter stacks.

def test_the_bets_fit_the_real_stack():
    strategy = SearchStrategy(AnyStack(StubStrategy()), QUICK)
    turn = play(*TO_TURN, stack=2000)  # 300 each, and 1700 left
    assert strategy.spot(turn.view()).actions == (CHECK, raise_to(600), raise_to(1700))
    facing = play(*TO_TURN, raise_to(1700), stack=2000).view()
    assert strategy.spot(facing).actions == (FOLD, CALL)
    river = play(*TO_TURN, raise_to(600), CALL, stack=2000).view()  # 900 each, and 1100 left
    assert strategy.spot(river).actions == (CHECK, raise_to(1100))
    # During the turn the river is planned for the same stack.
    start, _ = _split(turn.history)
    ending = strategy._root(1, 0, 2000, start, ()).children[0].children[0]
    assert ending.river.moves == (CALL_MOVE, 1700)


def test_flop_bets_fit_the_real_stack():
    strategy = SearchStrategy(AnyStack(StubStrategy()), FROM_FLOP)
    flop = play(*TO_FLOP, stack=2000)  # 300 each, and 1700 left
    assert strategy.spot(flop.view()).actions == (CHECK, raise_to(600), raise_to(1700))
    # During the flop, the turn and river are planned for the same stack.
    root = strategy._root(1, 0, 2000, _split(flop.history)[0], ())
    turn = root.children[0].children[0].river
    assert turn.moves == (CALL_MOVE, 600, 1700)
    assert turn.children[0].children[0].river.moves == (CALL_MOVE, 1700)
    after_a_bet = root.children[1].children[1].river  # 900 each, and 1100 left
    assert after_a_bet.moves == (CALL_MOVE, 1100)


@pytest.mark.parametrize("settings, start", [(QUICK, TO_TURN), (FROM_FLOP, TO_FLOP)])
def test_the_same_betting_with_another_stack_is_solved_again(settings, start):
    strategy = SearchStrategy(AnyStack(StubStrategy()), settings)
    for stack in (STACK, 1000, STACK):
        decision = strategy.decide(play(*start, stack=stack).view())
        fresh = SearchStrategy(AnyStack(StubStrategy()), settings)
        assert decision == fresh.decide(play(*start, stack=stack).view())
        assert decision.actions[-1] == raise_to(stack - 300)


def test_the_stored_strategy_is_asked_about_the_real_stack(monkeypatch):
    base, asked = StubStrategy(), set()
    spot = base.spot
    monkeypatch.setattr(base, "spot", lambda view: asked.add(view.stack) or spot(view))
    hand = play(*TO_TURN, stack=2000)
    SearchStrategy(base, QUICK).ranges(0, 0, 2000, tuple(hand.history))
    assert asked == {2000}


def test_with_full_stacks_the_order_of_the_wrappers_does_not_matter():
    view = play(*TO_TURN).view()
    inside = AnyStack(SearchStrategy(StubStrategy(), QUICK)).decide(view)
    assert SearchStrategy(AnyStack(StubStrategy()), QUICK).decide(view) == inside


@pytest.mark.parametrize("settings", [QUICK, FROM_FLOP], ids=["turn", "flop"])
@pytest.mark.parametrize("stack", [120, 350, 1000, 2700, 9900])
def test_whole_hands_with_any_stack(stack, settings):
    strategy = SearchStrategy(AnyStack(StubStrategy()), settings)
    rng = Random(stack)
    for number in range(6):
        hand = Hand.deal(rng, number % 2, stack)
        while not hand.finished:
            view = hand.view()
            decision = strategy.decide(view)
            if view.street in (settings.first_street, "turn", "river"):
                assert decision.source == "solved"
            likely = [a for a in decision.actions if a.kind != "fold"]
            if view.can_raise and rng.random() < 0.3:  # sizes that were not considered
                likely = [raise_to(rng.randint(view.min_raise_to, view.max_raise_to))]
            hand.act(rng.choice(likely))
        assert max(map(abs, hand.winnings())) <= stack


def test_without_the_c_part_it_says_so_before_playing(monkeypatch):
    monkeypatch.setattr("pokerbot.solving.solver._library", None)
    with pytest.raises(RuntimeError, match="pip install"):
        SearchStrategy(StubStrategy(), QUICK)


def test_without_the_flops_c_part_only_solving_from_the_flop_is_refused(monkeypatch):
    monkeypatch.setattr("pokerbot.solving.flop._library", None)
    SearchStrategy(StubStrategy(), QUICK)
    with pytest.raises(RuntimeError, match="pip install"):
        SearchStrategy(StubStrategy(), FROM_FLOP)


# Whole hands.

@pytest.mark.parametrize("opponent", ["random", "maniac"])
def test_whole_matches_run(strategy, opponent):
    played = play_match(GtoBot(strategy), OPPONENTS[opponent](), deals=4, seed=3)
    assert any(source == "solved" for _, source in played.sources)


def test_the_attacker_can_measure_it(strategy):
    attacker = Attacker(strategy, "turn")
    results = [attack_hand(attacker, 1, i) for i in range(4)]
    assert results == [attack_hand(Attacker(SearchStrategy(StubStrategy(), QUICK), "turn"), 1, i)
                       for i in range(4)]
    assert all(np.isfinite(results))


def test_every_random_hand_can_be_played(strategy):
    rng = Random(4)
    for number in range(6):
        hand = Hand.deal(rng, number % 2)
        while not hand.finished:
            view = hand.view()
            actions = strategy.decide(view).actions
            likely = [a for a in actions if a != FOLD] or actions
            hand.act(rng.choice(likely))
        assert sum(hand.winnings()) == 0

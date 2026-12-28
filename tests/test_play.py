import http.client
import json
import sys
from dataclasses import replace
from random import Random
from threading import Thread
from urllib.request import urlopen

import numpy as np
import pytest

from pokerbot import cli, download, play
from pokerbot.cards import DECK
from pokerbot.opponent_model import OpponentModel
from pokerbot.play import BOT, YOU, Choice, Game, Refused
from pokerbot.player_types import NEAR_BASELINE
from pokerbot.public import PublicState
from pokerbot.search import SearchStrategy, Settings
from pokerbot.solver import Sizes
from pokerbot.strategy import Decision
from pokerbot.stacks import AnyStack
from pokerbot.table import CALL, CHECK, FOLD, STACK, Action, Hand
from test_opponent_model import make_prior


@pytest.fixture
def file(tmp_path):
    return tmp_path / "play" / "hands.jsonl"


@pytest.fixture
def game(stub_strategy, file):
    return Game(AnyStack(stub_strategy), make_prior(), file, Random(3))


def as_dealt(state):
    """What does not depend on the cards of the hand that has just been dealt."""
    past = -1 if state["won"] is not None else None
    return {"results": state["results"][:past], "hand": state["hand"],
            **{part: state[part] for part in ("chips", "start", "game_hand")}}


def reopen(game):
    """What you get when you close the bot and start it again."""
    return Game(game.strategy, game.prior, game.file, Random(3))


def act(game, kind, raise_to=0):
    game.act(game.number, len(game.hand.history), kind, raise_to)


def play_on(game, rng, chances=(1, 6, 2)):
    """Finish the hand with random legal actions."""
    while not game.hand.finished:
        view = game.hand.view()
        kinds = ["fold", "passive", "raise"]
        kind = rng.choices(kinds, chances)[0]
        if kind == "raise" and view.can_raise:
            act(game, "raise", rng.randint(view.min_raise_to, view.max_raise_to))
        elif kind == "fold" and view.to_call:
            act(game, "fold")
        else:
            act(game, view.passive.kind)


def give_up(game):
    """Fold at the first bet."""
    play_on(game, Random(1), (1, 0, 0))


def play_hands(game, count):
    """Finish `count` hands. An even count leaves the button to you, so the bot cannot act first."""
    rng = Random(7)
    play_on(game, rng)
    while len(game.results) < count:
        game.next_hand(game.number)
        play_on(game, rng)


def finish_with(game, folded):
    """Play hands until one ends with a fold by `folded`, or at a showdown if it is None."""
    rng = Random(5)
    for _ in range(300):
        play_on(game, rng)
        if game.hand.folded == folded:
            return
        game.next_hand(game.number)
    raise AssertionError("no such hand came up")


# The game

def test_the_button_alternates_and_it_is_always_your_turn(game):
    rng, buttons = Random(1), []
    for number in range(1, 41):
        assert game.number == number
        buttons.append(game.hand.button)
        while not game.hand.finished:
            assert game.hand.actor == YOU
            view = game.hand.view()
            act(game, "fold" if view.to_call and rng.random() < 0.2 else view.passive.kind)
        assert game.number == number == len(game.results)
        game.next_hand(number)
    assert buttons == [0, 1] * 20


def test_results_add_up_and_the_bot_learns_from_every_hand(game):
    rng, total = Random(2), 0
    for _ in range(30):
        play_on(game, rng)
        total += game.hand.winnings()[YOU]
        game.next_hand(game.number)
    assert sum(game.results[:30]) == total
    deep = [hand for hand, _ in play.read_hands(game.file) if hand.stack >= 5000]
    assert 0 < game.bot.model.hands == len(deep) < len(game.results)


def test_the_bot_learns_only_what_it_may_see(game, monkeypatch):
    records = []
    monkeypatch.setattr(game.bot, "hand_over", records.append)
    finish_with(game, YOU)
    assert records[-1].seat == BOT and records[-1].shown is None
    assert records[-1].hole == game.hand.holes[BOT]
    game.next_hand(game.number)
    finish_with(game, None)
    assert records[-1].shown == game.hand.holes[YOU]


def test_the_bot_plays_its_adapted_strategy(game, monkeypatch):
    monkeypatch.setattr(game.bot, "adjust", lambda view, base: Decision(
        base.actions, tuple(float(a == view.passive) for a in base.actions), base.source))
    while not game.hand.finished:
        act(game, game.hand.view().passive.kind)
    game.next_hand(game.number)
    while not game.hand.finished:
        act(game, game.hand.view().passive.kind)
    assert game.hand.folded is None and game.choices
    for choice in game.choices:
        assert choice.action.kind in ("check", "call")
        assert choice.adapted != choice.base


QUICK = Settings(flop=Sizes((1.0,), (), 1), turn_on_flop=Sizes((), (), 0),
                 river_on_flop=Sizes((), (), 0), turn=Sizes((1.0,), (), 1),
                 river_on_turn=Sizes((), (), 0), river=Sizes((1.0,), (), 1),
                 flop_rounds=8, turn_rounds=4, turn_cards=4, river_rounds=8)


def test_a_game_with_solving_goes_on_after_a_restart(stub_strategy, file):
    """Chips carry over, so nearly every hand is played for another stack."""
    game = Game(SearchStrategy(AnyStack(stub_strategy), QUICK), make_prior(), file, Random(3))
    rng, solved, stacks = Random(4), 0, set()
    for _ in range(25):
        play_on(game, rng, (0, 6, 2))
        solved += sum(choice.base.source == "solved" for choice in game.choices)
        stacks.add(game.hand.stack)
        game.next_hand(game.number)
    assert solved > 10 and len(stacks) > 5
    # The saved hands are read back without solving anything.
    again = Game(SearchStrategy(AnyStack(stub_strategy), QUICK), make_prior(), file, Random(3))
    assert again.results == game.results and not again.strategy._solutions._items
    assert again.bot.model.hands == game.bot.model.hands


# The switch for solving against your habits from the flop on

@pytest.fixture
def solving(stub_strategy, file):
    return Game(SearchStrategy(AnyStack(stub_strategy), QUICK), make_prior(), file, Random(3))


def reach_the_flop(game):
    """Call and check until a hand has its flop and it is your turn."""
    while game.hand.finished or not game.hand.board:
        if game.hand.finished:
            game.next_hand(game.number)
        else:
            act(game, game.hand.view().passive.kind)


def test_the_switch_is_off_at_every_start(solving):
    assert solving.state()["flop_play"] == {"on": False, "now": False, "possible": True,
                                            "smallest_stack": 1000}
    solving.set_flop_play(True)
    assert solving.state()["flop_play"] == {"on": True, "now": True, "possible": True,
                                            "smallest_stack": 1000}
    assert not reopen(solving).state()["flop_play"]["on"]


def test_with_the_switch_on_the_bot_solves_against_your_habits_from_the_flop_on(solving):
    solving.set_flop_play(True)
    seen, rng = set(), Random(4)
    for _ in range(12):
        play_on(solving, rng, (0, 6, 2))
        for choice in solving.choices:
            seen.add(choice.view.street)
            solved = choice.view.street != "preflop"
            assert (choice.base is None) == solved == (choice.adapted.source == "solved")
        solving.next_hand(solving.number)
    assert seen == {"preflop", "flop", "turn", "river"}


def test_the_solver_adapts_by_the_bots_own_settings(solving):
    solving.bot.settings = replace(solving.bot.settings, smallest_trust=0.4, smallest_solved=3000)
    solving.set_flop_play(True)
    assert solving.solver.reading.settings == solving.bot.settings
    assert solving.state()["flop_play"]["smallest_stack"] == 3000


def test_a_solved_decision_is_not_shifted_once_more(solving, monkeypatch):
    """The solver has used the habits already."""
    shifted, adjust = [], solving.bot.adjust
    monkeypatch.setattr(solving.bot, "adjust",
                        lambda view, base: shifted.append(view.street) or adjust(view, base))
    solving.set_flop_play(True)
    streets = set()
    for _ in range(3):
        play_on(solving, Random(4), (0, 1, 0))
        streets.update(choice.view.street for choice in solving.choices)
        solving.next_hand(solving.number)
    assert streets == {"preflop", "flop", "turn", "river"} and set(shifted) == {"preflop"}


def test_the_solver_knows_what_was_learned_up_to_the_last_hand(solving):
    solving.set_flop_play(True)
    first = solving.solver
    assert first.settings == replace(QUICK, first_street="flop")
    assert first.base is solving.strategy.base
    assert first.reading.model is solving.bot.model and first.bigger_bets
    play_on(solving, Random(4), (0, 1, 0))
    solving.next_hand(solving.number)
    assert solving.solver is not first and not solving.solver._solutions._items
    solving.start_over()  # which begins with a new model
    assert solving.flop_play and solving.solver.reading.model is solving.bot.model


def test_with_the_switch_off_nothing_changes(solving, stub_strategy, tmp_path):
    """Switching on and off again before the flop leaves the bot as it was."""
    other = Game(solving.strategy, make_prior(), tmp_path / "other.jsonl", Random(3))
    other.set_flop_play(True)
    other.set_flop_play(False)
    for game in (solving, other):
        rng = Random(4)
        for _ in range(4):
            play_on(game, rng, (0, 6, 2))
            assert all(choice.base for choice in game.choices)
            game.next_hand(game.number)
    assert solving.state() == other.state()


@pytest.mark.parametrize("on", [True, False])
def test_a_hand_with_a_flop_goes_on_as_it_began(solving, on):
    solving.set_flop_play(not on)
    reach_the_flop(solving)
    solver = solving.solver
    solving.set_flop_play(on)
    assert solving.solver is solver
    assert solving.state()["flop_play"] == {"on": on, "now": not on, "possible": True,
                                            "smallest_stack": 1000}
    play_on(solving, Random(4), (0, 1, 0))
    assert {choice.base is None for choice in solving.choices
            if choice.view.street != "preflop"} == {not on}
    solving.next_hand(solving.number)
    assert solving.state()["flop_play"]["now"] == on


def test_choices_without_a_standard_are_shown_but_not_counted_as_moved(solving):
    solving.set_flop_play(True)
    reach_the_flop(solving)
    play_on(solving, Random(4), (0, 1, 0))
    state = solving.state()
    later = [choice for choice in state["choices"] if choice["street"] != "preflop"]
    assert later and all(option["usual"] is None for choice in later for option in choice["options"])
    for choice in state["choices"]:
        assert sum(option["played"] for option in choice["options"]) == pytest.approx(1)
        assert [option["chosen"] for option in choice["options"]].count(True) == 1
    assert len(solving.moves) == state["read"]["decisions"]
    assert sum(choice.base is not None for choice in solving.choices) == len(
        [choice for choice in state["choices"] if choice["street"] == "preflop"])


def test_the_switch_needs_a_bot_that_solves(game):
    assert not game.state()["flop_play"]["possible"]
    with pytest.raises(Refused, match="--no-solve"):
        game.set_flop_play(True)
    assert not game.flop_play and game.solver is None


def test_a_missing_c_part_leaves_the_switch_off(solving, monkeypatch):
    monkeypatch.setattr("pokerbot.flop._library", None)
    with pytest.raises(Refused, match="pip install"):
        solving.set_flop_play(True)
    assert not solving.flop_play and solving.solver is None


def test_the_switch_over_the_web(ask_for, solving):
    ask = ask_for(solving)
    status, state = ask("POST", "/api/flop-play", {"on": True})
    assert status == 200 and state["flop_play"]["on"] and solving.flop_play
    for body in ({}, {"on": 1}, {"on": "true"}, {"on": True, "hand": 1}):
        assert ask("POST", "/api/flop-play", body)[0] == 400
    assert not ask("POST", "/api/flop-play", {"on": False})[1]["flop_play"]["on"]


def test_the_web_says_why_the_switch_is_refused(ask):
    status, state = ask("POST", "/api/flop-play", {"on": True})
    assert status == 409 and "--no-solve" in state["error"] and not state["flop_play"]["on"]


def test_hands_saved_with_another_strategy_still_count(game):
    play_hands(game, 12)
    other = Game(AnyStack(type(game.strategy.base)(weak=(0.2, 0.6, 0.2))), make_prior(), game.file,
                 Random(3))
    assert other.results == game.results and other.bot.model.hands == game.bot.model.hands


def test_stale_requests_change_nothing(game):
    step = len(game.hand.history)
    kind = game.hand.view().passive.kind
    game.act(1, step, kind)
    after = list(game.hand.history)
    for hand, when in ((1, step), (2, len(after)), (0, len(after))):
        with pytest.raises(Refused, match="moved on"):
            game.act(hand, when, kind)
    assert game.hand.history == after


def test_illegal_actions_are_refused(game):
    assert game.hand.view().to_call == 50
    for kind, size in (("check", 0), ("raise", 150), ("raise", 10_001), ("dance", 0)):
        with pytest.raises(Refused):
            act(game, kind, size)
    with pytest.raises(Refused, match="Finish this hand"):
        game.next_hand(1)
    with pytest.raises(Refused, match="stay hidden"):
        game.reveal(1)
    assert not game.hand.history


def test_folding_when_checking_is_free_is_refused(game):
    game.hand = Hand(DECK[:9], BOT)
    game.hand.act(CALL)
    with pytest.raises(Refused, match="for free"):
        act(game, "fold")


def test_nothing_happens_after_the_hand_but_the_next_one(game):
    act(game, "fold")
    assert game.results == [-50]
    with pytest.raises(Refused, match="over"):
        act(game, "fold")
    game.next_hand(1)
    with pytest.raises(Refused):
        game.next_hand(1)
    assert game.number == 2


# Playing until one player has all the chips

def lose_all_in(game, winner):
    """End the current hand with an all-in that `winner` wins, whatever the bot would do."""
    aces, sevens = ["As", "Ah"], ["7c", "2d"]
    holes = aces + sevens if winner == YOU else sevens + aces
    if game.hand.finished:  # the bot had folded, so this would count the same hand twice
        game.next_hand(game.number)
    game.hand = Hand([*holes, *"Kd Qs 9h 4c 3s".split()], YOU, min(game.chips))
    game.hand.act(Action("raise", game.hand.view().max_raise_to))
    game.hand.act(CALL)
    game._let_bot_act()


def test_chips_carry_over_until_one_player_has_them_all(game):
    rng, chips, sizes = Random(12), [STACK, STACK], set()
    for _ in range(3000):
        assert game.chips == tuple(chips) and game.hand.stack == min(chips)
        sizes.add(min(chips))
        play_on(game, rng)
        won = game.hand.winnings()[YOU]
        chips = [chips[YOU] + won, chips[BOT] - won]
        state = game.state()
        assert state["chips_after"] == tuple(chips) and sum(chips) == 2 * STACK
        assert state["over"] == (0 in chips)
        if state["over"]:
            break
        game.next_hand(game.number)
    assert state["over"] and len(sizes) > 3
    assert state["games"] == [int(chips[YOU] > 0), int(chips[BOT] > 0)] and state["game"] == 1
    hands = game.number
    assert state["game_hand"] == hands
    game.next_hand(hands)
    state = game.state()
    assert state["chips"] == (STACK, STACK) and not (state["over"] and not game.hand.finished)
    assert (state["game"], state["game_hand"], state["hand"]) == (2, 1, hands + 1)


@pytest.mark.parametrize("winner", [YOU, BOT])
def test_the_winner_of_a_game_is_counted_once(game, winner):
    lose_all_in(game, winner)
    state = game.state()
    assert state["over"] and state["games"][winner] == 1 and sum(state["games"]) == 1
    assert state["chips_after"][winner] == 2 * STACK
    game.next_hand(game.number)
    assert game.state()["games"] == state["games"]


def test_a_new_game_starts_with_the_stacks_you_choose(game):
    game.new_game(1, 3000, 12_000)
    state = game.state()
    assert state["chips"] == state["start"] == (3000, 12_000)
    assert (state["hand"], state["game"], state["game_hand"]) == (1, 1, 1)
    assert state["turn"]["max"] == game.hand.stack == 3000  # nobody can lose more than that
    lose_all_in(game, YOU)
    assert game.state()["chips_after"] == (6000, 9000) and not game.state()["over"]
    game.next_hand(1)
    assert game.chips == (6000, 9000)


def test_the_next_game_starts_with_the_same_stacks(game):
    game.new_game(1, 3000, 12_000)
    lose_all_in(game, BOT)
    assert game.state()["games"] == [0, 1]
    game.next_hand(1)
    assert game.chips == (3000, 12_000)


def test_leaving_a_game_counts_for_nobody(game):
    act(game, "fold")
    game.new_game(1, 5000, 5000)
    state = game.state()
    assert state["games"] == [0, 0] and state["results"] == [-50]
    assert (state["hand"], state["game"], state["game_hand"]) == (2, 1, 1)


def test_a_hand_you_have_acted_in_must_be_finished_first(game):
    act(game, "call")
    if not game.hand.finished:
        with pytest.raises(Refused, match="Finish this hand"):
            game.new_game(1, 5000, 5000)
    assert game.chips == (STACK, STACK)
    with pytest.raises(Refused, match="moved on"):
        game.new_game(7, 5000, 5000)


@pytest.mark.parametrize("you, bot", [(99, 5000), (5000, 99), (0, 100), (-100, 5000),
                                      (10_001, 10_000), (100, 19_901)])
def test_stacks_the_bot_cannot_play_are_refused(game, you, bot):
    before = game.hand
    with pytest.raises(Refused, match="Each stack must be"):
        game.new_game(1, you, bot)
    assert game.hand is before and game.chips == (STACK, STACK)


@pytest.mark.parametrize("you, bot", [(100, 100), (100, 19_900), (19_900, 100), (STACK, STACK)])
def test_the_largest_differences_can_be_played(game, you, bot):
    game.new_game(1, you, bot)
    rng = Random(2)
    for _ in range(30):
        play_on(game, rng)
        assert sum(game.state()["chips_after"]) == you + bot
        game.next_hand(game.number)


def test_blinds_that_take_a_whole_stack_deal_the_hand_out(game):
    game.chips = (30, 9970)
    game._deal()
    state = game.state()
    assert game.hand.finished and len(state["frames"]) == 4 and state["turn"] is None
    assert state["frames"][0]["bets"] == (30, 30)
    assert sorted(state["chips_after"]) in ([0, 10_000], [60, 9940], [30, 9970])


def test_a_new_game_is_kept_before_its_first_hand_ends(game):
    game.new_game(1, 700, 900)
    assert not game.hand.finished
    again = reopen(game)
    assert again.chips == again.start == (700, 900)
    assert (again.results, again.number, again.games) == ([], 1, [0, 0])
    again.start_over()
    assert reopen(again).start == (STACK, STACK)


@pytest.mark.parametrize("ending", ["carry on", "game over", "other stacks"])
def test_a_restart_goes_on_with_the_same_game(game, ending):
    game.new_game(1, 4000, 6000)
    give_up(game)
    if ending == "game over":
        game.next_hand(game.number)
        lose_all_in(game, YOU)
        game.next_hand(game.number)
        lose_all_in(game, YOU)
        assert game.state()["over"]
    if ending == "other stacks":
        game.new_game(game.number, 2000, 700)
        give_up(game)
    again = reopen(game)
    game.next_hand(game.number)
    assert again.chips == game.chips and again.start == game.start
    assert as_dealt(again.state()) == as_dealt(game.state())
    assert again.state()["games"] == [int(ending == "game over"), 0]


def test_hands_from_before_there_were_games_still_count(game, file):
    """Every one of those began with full stacks, even after an all-in."""
    old = [{"button": 0, "deck": DECK[:9], "actions": [["fold", 0]]},
           {"button": 1, "deck": [*"As Ah 7c 2d Kd Qs 9h 4c 3s".split()],
            "actions": [["raise", STACK], ["call", 0]]}]
    file.parent.mkdir(exist_ok=True)
    file.write_text("".join(json.dumps(line) + "\n" for line in old))
    again = reopen(game)
    state = again.state()
    assert state["results"] == [-50, STACK] and again.bot.model.hands == 2
    assert again.chips == (STACK, STACK) and state["games"] == [0, 0]
    assert (state["game"], state["game_hand"], state["hand"]) == (1, 1, 3)
    give_up(again)
    assert reopen(again).results[:3] == again.results


def test_short_hands_teach_the_bot_nothing(game, monkeypatch):
    smallest = game.bot.settings.smallest_stack
    for stack, learned in ((smallest - 1, 0), (smallest, 1)):
        game.start_over()
        game.new_game(1, stack, STACK)
        play_on(game, Random(1), (1, 0, 0))
        assert len(game.results) == 1 and game.bot.model.hands == learned
        assert bool(game.state()["habits"]) == bool(learned)


# What the page is told

def test_the_bots_cards_stay_hidden(game):
    """The page must not hold the cards anywhere, or its source would give them away."""
    rng, seen = Random(4), set()
    for _ in range(60):
        while True:
            state = game.state()
            over = game.hand.finished
            showdown = over and game.hand.folded is None
            seen.add((over, showdown))
            if not showdown:
                text = json.dumps({k: v for k, v in state.items() if k != "recent"})
                assert not any(f'"{card}"' in text for card in game.hand.holes[BOT])
                assert state["bot_cards"] is None and state["choices"] == []
                assert state["made"] is None
            if over:
                break
            view = game.hand.view()
            act(game, "fold" if view.to_call and rng.random() < 0.2 else view.passive.kind)
        assert state["recent"][0]["bot_cards"] == (game.hand.holes[BOT] if showdown else None)
        game.next_hand(game.number)
    assert seen == {(False, False), (True, False), (True, True)}


def test_you_can_ask_to_see_the_cards_after_a_fold(game):
    finish_with(game, YOU)
    game.reveal(game.number)
    state = game.state()
    assert state["bot_cards"] == game.hand.holes[BOT]
    assert len(state["choices"]) == len(game.choices)
    game.next_hand(game.number)
    assert game.state()["bot_cards"] is None


def test_showdown_names_both_hands(game):
    game.hand = Hand("As Ad 7c 2d Ah Kc 7d 7h 3s".split(), YOU)
    for action in [CALL] + [CHECK] * 7:
        game.hand.act(action)
    assert game.state()["made"] == ["a full house", "trips"]


def test_the_turn_lists_what_is_legal(game):
    assert game.state()["turn"] == {"to_call": 50, "min": 200, "max": STACK}
    act(game, "fold")
    assert game.state()["turn"] is None and game.state()["won"] == -50


def test_frames_follow_the_hand(game):
    rng = Random(6)
    for _ in range(40):
        play_on(game, rng)
        hand, steps = game.hand, play.frames(game.hand, game.chips)
        assert len(steps) == len(hand.history) + 1
        assert steps[0]["bets"] == ((50, 100) if hand.button == 0 else (100, 50))
        assert steps[-1]["stacks"] == tuple(had - paid for had, paid in
                                            zip(game.chips, hand.contributed))
        assert steps[-1]["pot"] == sum(hand.contributed)
        assert steps[-1]["board"] == hand.board
        assert all(step["pot"] + sum(step["stacks"]) == 2 * STACK for step in steps)
        game.next_hand(game.number)


def test_actions_are_described_as_at_a_table():
    def said(state, seat, action):
        return play.describe_action(state, seat, action, (STACK, STACK))

    state = PublicState(YOU)
    assert said(state, YOU, FOLD) == "Fold"
    assert said(state, YOU, CALL) == "Call 50"
    assert said(state, YOU, Action("raise", 1200)) == "Raise to 1,200"
    assert said(state, YOU, Action("raise", STACK)) == "Raise to 10,000, all in"
    shoved = state.after_raise(YOU, STACK)
    assert said(shoved, BOT, CALL) == "Call 9,900, all in"
    state.bets = [0, 0]
    assert said(state, BOT, CHECK) == "Check"
    assert said(state, BOT, Action("raise", 300)) == "Bet 300"


def test_an_all_in_names_the_player_it_puts_all_in():
    def said(state, seat, action, chips):
        return play.describe_action(state, seat, action, chips)

    state, shove = PublicState(YOU, 3000), Action("raise", 3000)
    assert said(state, YOU, shove, (3000, 9000)) == "Raise to 3,000, all in"
    assert said(state, YOU, shove, (9000, 3000)) == "Raise to 3,000, puts the bot all in"
    assert said(state, BOT, shove, (3000, 9000)) == "Raise to 3,000, puts you all in"
    shoved = state.after_raise(YOU, 3000)
    assert said(shoved, BOT, CALL, (3000, 9000)) == "Call 2,900"
    assert said(shoved, BOT, CALL, (9000, 3000)) == "Call 2,900, all in"


def test_the_bots_decisions_are_shown_next_to_the_baseline(game):
    finish_with(game, None)
    choices = game.state()["choices"]
    assert len(choices) == len(game.choices) > 0
    for shown, choice in zip(choices, game.choices):
        assert shown["street"] == choice.view.street
        assert [o["usual"] for o in shown["options"]] == list(choice.base.probabilities)
        assert [o["played"] for o in shown["options"]] == list(choice.adapted.probabilities)
        assert [o["chosen"] for o in shown["options"]].count(True) == 1


def test_a_first_bet_is_not_called_a_raise():
    hand = Hand(DECK[:9], YOU)
    for action in (CALL, CHECK):
        hand.act(action)
    actions = (CHECK, Action("raise", 200), Action("raise", 9_900))
    decision = Decision(actions, (0.5, 0.25, 0.25), "exact")
    shown = play.describe_choice(Choice(hand.view(), decision, decision, CHECK), (STACK, STACK))
    assert [o["text"] for o in shown["options"]] == ["Check", "Bet 200", "Bet 9,900, all in"]


def test_the_read_says_how_far_the_play_moved(game, monkeypatch):
    assert (game.state()["read"]["moved"], game.state()["read"]["decisions"]) == (0, 0)
    monkeypatch.setattr(game.bot, "adjust", lambda view, base: Decision(
        base.actions, (0.0,) * (len(base.actions) - 1) + (1.0,), base.source))
    act(game, "call")
    # The bot has now decided, but that may hint at its cards until the hand is over.
    assert game.choices and game.state()["read"]["decisions"] == 0
    play_on(game, Random(1), (1, 0, 0))
    read = game.state()["read"]
    moves = [1 - choice.base.probabilities[-1] for choice in game.choices]
    assert read["decisions"] == len(moves)
    assert read["moved"] == pytest.approx(np.mean(moves)) and read["moved"] > 0


def test_the_read_names_the_type_you_look_like(game):
    read = game.state()["read"]
    assert read["model"] == "types" and read["type"] == NEAR_BASELINE and read["trust"] == 0
    play_on(game, Random(1), (0, 1, 0))
    for _ in range(12):
        game.next_hand(game.number)
        play_on(game, Random(1), (0, 1, 0))
    read, likely = game.state()["read"], game.bot.model.models["types"].likely()
    name = "calls nearly everything before the flop"
    assert read["type"] == name and read["type_chance"] == likely[name] > 0.3


def test_habits_are_counted_from_your_actions_only(game):
    act(game, "fold")
    (row,) = game.state()["habits"]
    assert (row["street"], row["facing"], row["count"]) == ("preflop", True, 1)
    assert (row["fold"], row["raise"]) == (1, 0)
    # The prior folds 40% and raises 20% whenever it can.
    assert (row["usual_fold"], row["usual_raise"]) == pytest.approx((0.4, 0.2))


def test_the_rate_needs_some_hands():
    assert play.rate([100] * 29) is None
    result = play.rate([100, -50] * 50)
    assert result["rate"] == pytest.approx(25)
    assert result["margin"] == pytest.approx(1.96 * np.std([100, -50] * 50, ddof=1) / 10)


@pytest.mark.parametrize("mean, hands, expected", [
    # Every other hand is 100 chips above or below the mean, so the margin is close to
    # 196 / sqrt(hands): 19.6 chips over 100 hands, and 36 over 30.
    (1000, 28, None), (0, 100, "close"), (19, 100, "close"), (21, 100, "ahead"),
    (29, 100, "ahead"), (31, 100, "winning"), (-21, 100, "behind"), (-31, 100, "losing"),
    (1000, 30, "ahead"), (1000, 98, "ahead"), (-1000, 98, "behind"),
])
def test_a_winner_is_only_named_on_strong_evidence(mean, hands, expected):
    assert play.verdict([mean + 100, mean - 100] * (hands // 2)) == expected


def test_equal_players_are_rarely_given_a_winner():
    """The page is read after every hand, so every hand is a chance to be wrong."""
    rng, named, left_out = Random(6), 0, 0
    for _ in range(100):
        results = [rng.choice((-1, 1)) * rng.choice((50, 100, 300, 1000)) for _ in range(300)]
        seen = {play.verdict(results[:hands]) for hands in range(30, 301, 3)}
        named += bool(seen & {"winning", "losing"})
        left_out += bool(seen - {"close"})
    assert left_out > 10 and named <= 5


def test_the_verdict_judges_the_adjusted_result(game):
    game.results, game.adjusted = [1000, 900] * 60, [-1000, -900] * 60
    assert game.state()["verdict"] == "losing"


def test_the_page_has_words_for_every_model():
    page = play.PAGE.read_text(encoding="utf-8")
    words = page[page.index("({types: "):page.index("})[model]")]
    for name in OpponentModel(make_prior()).models:
        assert f"{name}: " in words


def test_the_page_has_words_for_every_verdict():
    page = play.PAGE.read_text()
    for name in ("close", "ahead", "behind", "winning", "losing"):
        assert f'    {name}: "' in page


def test_only_the_last_hands_are_listed(game):
    while len(game.results) < play.RECENT_HANDS + 3:
        play_on(game, Random(1), (1, 0, 0))
        if len(game.results) < play.RECENT_HANDS + 3:
            game.next_hand(game.number)
    recent = game.state()["recent"]
    assert [hand["number"] for hand in recent] == list(range(play.RECENT_HANDS + 3, 3, -1))
    assert [hand["won"] for hand in recent] == game.results[:2:-1]


def test_the_adjusted_result_leaves_out_the_board_cards_luck(game):
    play_hands(game, 40)
    hands, state = [hand for hand, _ in play.read_hands(game.file)], game.state()
    assert state["results"] == [hand.winnings()[YOU] for hand in hands]
    assert state["adjusted"] == [round(hand.winnings()[YOU] - play.board_luck(hand))
                                 for hand in hands]
    assert state["adjusted"] != state["results"]
    assert state["adjusted_rate"] == play.rate(state["adjusted"])


def test_the_adjusted_result_says_nothing_during_a_hand(game):
    """It uses the bot's cards, so it may only change once the hand is over."""
    rng = Random(9)
    before = {"adjusted": [], "adjusted_rate": None, "verdict": None}
    for number in range(1, 41):
        while not game.hand.finished:
            state = game.state()
            for part in ("adjusted", "adjusted_rate", "verdict"):
                assert state[part] == before[part]
            view = game.hand.view()
            act(game, "fold" if view.to_call and rng.random() < 0.2 else view.passive.kind)
        before = json.loads(json.dumps(game.state()))
        assert len(before["adjusted"]) == number
        game.next_hand(game.number)


# Keeping the hands

def test_the_bot_remembers_you_after_a_restart(game):
    play_hands(game, 26)
    again = reopen(game)
    before, after = game.state(), again.state()
    assert len(before["results"]) == 26 and again.number == 27 and again.hand.button == YOU
    for part in ("trust", "model", "type", "type_chance", "hands", "resets"):
        assert after["read"][part] == before["read"][part]
    for part in ("results", "adjusted", "recent", "habits", "rate", "adjusted_rate"):
        assert after[part] == before[part]
    for spot, logs in game.bot.model.models["leaks"]._logs.items():
        assert np.array_equal(logs, again.bot.model.models["leaks"]._logs[spot])


def test_a_line_cut_off_by_a_crash_is_dropped(game, file):
    play_hands(game, 2)
    with file.open("a") as stream:
        stream.write('{"button": 1, "de')
    again = reopen(game)
    assert again.results == game.results
    act(again, "fold")
    assert len(play.read_hands(file)) == 3


@pytest.mark.parametrize("damaged", [
    "nonsense", "[]", '{"button": 0}', '{"button": 0, "deck": ["As"], "actions": []}',
    json.dumps({"button": 0, "deck": DECK[:9], "actions": [["call", 0]]}),
    *(json.dumps({"new_game": chips}) for chips in ([0, 100], [100], [15_000, 5001], ["1", "1"])),
    *(json.dumps({"button": 0, "deck": DECK[:9], "actions": [["fold", 0]], "chips": chips})
      for chips in ([0, 5000], [15_000, 5001], [5000], 7, [5000.0, 5000], ["5000", "5000"])),
])
def test_a_damaged_line_is_named(game, file, damaged):
    play_hands(game, 2)
    first, second = file.read_text().splitlines()
    file.write_text(f"{first}\n{damaged}\n{second}\n")
    with pytest.raises(ValueError, match="Line 2 of .*hands.jsonl is damaged"):
        play.read_hands(file)


def test_starting_over_keeps_the_old_hands_in_another_file(game, file):
    act(game, "fold")
    saved = file.read_text()
    game.start_over()
    assert (game.number, game.results, game.adjusted, game.recent) == (1, [], [], [])
    assert game.bot.model.hands == 0
    assert not game.habits and not file.exists()
    (old,) = file.parent.iterdir()
    assert old.read_text() == saved
    game.start_over()  # with no finished hand there is nothing to keep
    assert list(file.parent.iterdir()) == [old]


# The server

@pytest.fixture
def ask_for():
    """Start the server for a game, and return how to ask it something."""
    servers = []

    def ask_for(game):
        server = play.make_server(game, 0)
        servers.append(server)
        Thread(target=server.serve_forever, daemon=True).start()

        def ask(method, path, body=None, **headers):
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            headers = {"Content-Type": "application/json", **headers} if method == "POST" else headers
            content = body if isinstance(body, str) else json.dumps(body)
            connection.request(method, path, content if method == "POST" else None, headers)
            answer = connection.getresponse()
            text = answer.read().decode()
            is_json = answer.getheader("Content-Type") == "application/json"
            connection.close()
            return answer.status, json.loads(text) if is_json else text

        ask.server = server
        return ask

    yield ask_for
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def ask(ask_for, game):
    return ask_for(game)


def test_a_hand_over_the_web(ask, game):
    status, page = ask("GET", "/")
    assert status == 200 and "<title>Play the bot</title>" in page
    status, state = ask("GET", "/api/state")
    assert status == 200 and state["hand"] == 1 and state["turn"]["to_call"] == 50
    status, state = ask("POST", "/api/act",
                        {"hand": 1, "step": 0, "kind": "fold", "raise_to": 0})
    assert status == 200 and state["won"] == -50
    status, state = ask("POST", "/api/reveal", {"hand": 1})
    assert status == 200 and state["bot_cards"] == list(game.hand.holes[BOT])
    assert ask("POST", "/api/next", {"hand": 1})[1]["hand"] == 2
    status, state = ask("POST", "/api/new-game", {"hand": 2, "you": 700, "bot": 900})
    assert status == 200 and state["chips"] == [700, 900]
    assert ask("POST", "/api/start-over", {})[1]["results"] == []


def test_a_refused_action_says_why_and_shows_the_table(ask):
    status, state = ask("POST", "/api/act", {"hand": 1, "step": 0, "kind": "check", "raise_to": 0})
    assert status == 409 and "Cannot check" in state["error"] and state["hand"] == 1


@pytest.mark.parametrize("body", [
    "", "nonsense", "[]", "{}", {"hand": 1}, {"hand": "1", "step": 0, "kind": "fold", "raise_to": 0},
    {"hand": 1, "step": 0, "kind": "fold", "raise_to": 0, "extra": 1},
    {"hand": True, "step": 0, "kind": "fold", "raise_to": 0}, '"' + "x" * play.MAX_REQUEST + '"',
])
def test_bad_requests(ask, game, body):
    assert ask("POST", "/api/act", body)[0] == 400
    assert not game.hand.history


def test_other_websites_cannot_play(ask, game):
    fold = {"hand": 1, "step": 0, "kind": "fold", "raise_to": 0}
    assert ask("POST", "/api/act", fold, **{"Content-Type": "text/plain"})[0] == 415
    assert ask("POST", "/api/act", fold, Host="evil.example:8000")[0] == 403
    assert ask("GET", "/api/state", Host="evil.example")[0] == 403
    assert ask("GET", "/api/state", Host="127.0.0.1.evil.example")[0] == 403
    assert ask("GET", "/api/state", Host="localhost.evil.example:8000")[0] == 403
    assert ask("GET", "/api/state", Host="localhost:8000")[0] == 200
    assert not game.hand.history


def test_only_this_computer_can_connect(ask):
    assert ask.server.server_address[0] == "127.0.0.1"


def test_other_websites_cannot_frame_the_page(ask):
    with urlopen(f"http://127.0.0.1:{ask.server.server_port}/") as answer:
        assert answer.headers["X-Frame-Options"] == "DENY"


def test_unknown_addresses(ask):
    assert ask("GET", "/secrets")[0] == 404
    assert ask("POST", "/api/cheat", {})[0] == 404


# Starting it

@pytest.fixture
def start(monkeypatch, stub_strategy, tmp_path):
    """Run the command, and return the addresses it opened in the browser."""
    opened = []
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    monkeypatch.setattr(cli, "TrainedStrategy", lambda folder: stub_strategy)
    monkeypatch.setattr(cli, "GtoStrategy", lambda gaps: stub_strategy)
    monkeypatch.setattr(download, "get", lambda: None)
    monkeypatch.setattr(download, "is_ready", lambda: True)
    monkeypatch.setattr(play, "load_prior", lambda strategy, label: make_prior())
    monkeypatch.setattr(play, "warm_up", lambda: None)
    monkeypatch.setattr(play.webbrowser, "open", opened.append)

    def stop(server):
        raise KeyboardInterrupt

    monkeypatch.setattr(play.ThreadingHTTPServer, "serve_forever", stop)

    def start(*args):
        monkeypatch.setattr(sys, "argv", ["play", *args])
        play.main()
        return opened

    return start


def test_starting_opens_the_page(start, capsys):
    (address,) = start("--port", "0")
    assert address.startswith("http://127.0.0.1:") and address in capsys.readouterr().out


def test_starting_without_a_browser(start):
    assert start("--port", "0", "--no-browser") == []


@pytest.fixture
def started(start, monkeypatch):
    """Run the command, and return the strategy it plays and the name of its habits."""
    labels, strategies, make_game = [], [], play.Game
    monkeypatch.setattr(play, "load_prior",
                        lambda strategy, label: labels.append(label) or make_prior())
    monkeypatch.setattr(play, "Game", lambda strategy, *rest: strategies.append(strategy)
                        or make_game(strategy, *rest))

    def started(*args):
        start("--no-browser", "--port", "0", *args)
        return strategies[-1], labels[-1]

    return started


def test_it_plays_our_strategy_and_solves_the_turn_and_river(started, stub_strategy):
    strategy, habits = started()
    assert isinstance(strategy, SearchStrategy) and strategy.settings == Settings()
    assert strategy.base.base is stub_strategy
    assert habits == f"trained-{download.NAME}"


def test_other_ways_to_play_can_be_chosen(started, stub_strategy, monkeypatch):
    strategy, habits = started("--no-solve")
    assert isinstance(strategy, AnyStack) and habits == f"trained-{download.NAME}"
    # These do not need our download.
    monkeypatch.setattr(download, "get", None)
    monkeypatch.setattr(download, "is_ready", lambda: False)
    strategy, habits = started("--published")
    assert isinstance(strategy, SearchStrategy) and habits == "nearest"
    assert started("--trained", "folder/ours")[1] == "trained-ours"


def test_the_strategy_is_fetched_before_the_start(started, monkeypatch):
    ready = []
    monkeypatch.setattr(download, "is_ready", lambda: bool(ready))
    monkeypatch.setattr(download, "get", lambda: ready.append(True))
    started()
    assert ready == [True]


def test_a_failed_download_says_what_to_do(start, monkeypatch, capsys):
    def fail():
        raise OSError("The download was cut off")

    monkeypatch.setattr(download, "get", fail)
    with pytest.raises(SystemExit):
        start()
    message = capsys.readouterr().err
    assert "cut off" in message and "Run this command again" in message


def test_without_the_c_part_it_says_what_to_do(start, monkeypatch, capsys):
    monkeypatch.setattr("pokerbot.solver._library", None)
    with pytest.raises(SystemExit):
        start()
    message = capsys.readouterr().err
    assert "pip install" in message and "--no-solve" in message
    assert start("--no-solve", "--no-browser", "--port", "0") == []


def test_a_missing_strategy_says_what_to_run(start, monkeypatch, capsys):
    def missing(gaps):
        raise FileNotFoundError("Run `python -m pokerbot.baseline` first to get the strategy")

    monkeypatch.setattr(cli, "GtoStrategy", missing)
    with pytest.raises(SystemExit):
        start("--published")
    assert "pokerbot.baseline" in capsys.readouterr().err


def test_a_port_in_use_says_what_to_do(start, monkeypatch, capsys):
    def busy(game, port):
        raise OSError(48, "Address already in use")

    monkeypatch.setattr(play, "make_server", busy)
    with pytest.raises(SystemExit):
        start()
    message = capsys.readouterr().err
    assert "already running" in message and "--port 8001" in message


def test_damaged_hands_stop_the_start_with_a_message(start, tmp_path, capsys):
    (tmp_path / "play").mkdir()
    (tmp_path / "play" / "hands.jsonl").write_text("nonsense\n")
    with pytest.raises(SystemExit):
        start()
    assert "Line 1 of" in capsys.readouterr().err

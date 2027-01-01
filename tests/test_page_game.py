import json
from dataclasses import replace
from random import Random

import numpy as np
import pytest

from pokerbot.game.cards import DECK
from pokerbot.game.table import CALL, STACK, Action, Hand
from pokerbot.page.game import BOT, YOU, Game, Refused
from pokerbot.page.saved_hands import read_hands
from pokerbot.page.screen import page_state
from pokerbot.solving.search import SearchStrategy
from pokerbot.strategies.stacks import AnyStack
from pokerbot.strategies.strategy import Decision

from conftest import QUICK
from page_games import act, as_dealt, finish_with, give_up, play_hands, play_on, reopen
from players import make_prior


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
    deep = [hand for hand, _ in read_hands(game.file) if hand.stack >= 5000]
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


def test_a_game_with_solving_goes_on_after_a_restart(solving, stub_strategy):
    """Chips carry over, so nearly every hand is played for another stack."""
    rng, solved, stacks = Random(4), 0, set()
    for _ in range(25):
        play_on(solving, rng, (0, 6, 2))
        solved += sum(choice.base.source == "solved" for choice in solving.choices)
        stacks.add(solving.hand.stack)
        solving.next_hand(solving.number)
    assert solved > 10 and len(stacks) > 5
    # The saved hands are read back without solving anything.
    unused = SearchStrategy(AnyStack(stub_strategy), QUICK)
    again = Game(unused, solving.prior, solving.file, Random(3))
    assert again.results == solving.results and not unused._solutions._items
    assert again.bot.model.hands == solving.bot.model.hands


# The switch for solving against your habits from the flop on

def reach_the_flop(game):
    """Call and check until a hand has its flop and it is your turn."""
    while game.hand.finished or not game.hand.board:
        if game.hand.finished:
            game.next_hand(game.number)
        else:
            act(game, game.hand.view().passive.kind)


def test_the_switch_is_off_at_every_start(solving):
    assert page_state(solving)["flop_play"] == {"on": False, "now": False, "possible": True,
                                                "smallest_stack": 1000}
    solving.set_flop_play(True)
    assert page_state(solving)["flop_play"] == {"on": True, "now": True, "possible": True,
                                                "smallest_stack": 1000}
    assert not page_state(reopen(solving))["flop_play"]["on"]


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
    assert page_state(solving)["flop_play"]["smallest_stack"] == 3000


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
    assert first.settings == replace(solving.strategy.settings, first_street="flop")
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
    assert page_state(solving) == page_state(other)


@pytest.mark.parametrize("on", [True, False])
def test_a_hand_with_a_flop_goes_on_as_it_began(solving, on):
    solving.set_flop_play(not on)
    reach_the_flop(solving)
    solver = solving.solver
    solving.set_flop_play(on)
    assert solving.solver is solver
    assert page_state(solving)["flop_play"] == {"on": on, "now": not on, "possible": True,
                                                "smallest_stack": 1000}
    play_on(solving, Random(4), (0, 1, 0))
    assert {choice.base is None for choice in solving.choices
            if choice.view.street != "preflop"} == {not on}
    solving.next_hand(solving.number)
    assert page_state(solving)["flop_play"]["now"] == on


def test_choices_without_a_standard_are_shown_but_not_counted_as_moved(solving):
    solving.set_flop_play(True)
    reach_the_flop(solving)
    play_on(solving, Random(4), (0, 1, 0))
    state = page_state(solving)
    later = [choice for choice in state["choices"] if choice["street"] != "preflop"]
    assert later and all(option["usual"] is None for choice in later for option in choice["options"])
    for choice in state["choices"]:
        assert sum(option["played"] for option in choice["options"]) == pytest.approx(1)
        assert [option["chosen"] for option in choice["options"]].count(True) == 1
    assert len(solving.moves) == state["read"]["decisions"]
    assert sum(choice.base is not None for choice in solving.choices) == len(
        [choice for choice in state["choices"] if choice["street"] == "preflop"])


def test_the_switch_needs_a_bot_that_solves(game):
    assert not page_state(game)["flop_play"]["possible"]
    with pytest.raises(Refused, match="--no-solve"):
        game.set_flop_play(True)
    assert not game.flop_play and game.solver is None


def test_a_missing_c_part_leaves_the_switch_off(solving, monkeypatch):
    monkeypatch.setattr("pokerbot.solving.flop._library", None)
    with pytest.raises(Refused, match="pip install"):
        solving.set_flop_play(True)
    assert not solving.flop_play and solving.solver is None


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
        state = page_state(game)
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
    state = page_state(game)
    assert state["chips"] == (STACK, STACK) and not (state["over"] and not game.hand.finished)
    assert (state["game"], state["game_hand"], state["hand"]) == (2, 1, hands + 1)


@pytest.mark.parametrize("winner", [YOU, BOT])
def test_the_winner_of_a_game_is_counted_once(game, winner):
    lose_all_in(game, winner)
    state = page_state(game)
    assert state["over"] and state["games"][winner] == 1 and sum(state["games"]) == 1
    assert state["chips_after"][winner] == 2 * STACK
    game.next_hand(game.number)
    assert page_state(game)["games"] == state["games"]


def test_a_new_game_starts_with_the_stacks_you_choose(game):
    game.new_game(1, 3000, 12_000)
    state = page_state(game)
    assert state["chips"] == state["start"] == (3000, 12_000)
    assert (state["hand"], state["game"], state["game_hand"]) == (1, 1, 1)
    assert state["turn"]["max"] == game.hand.stack == 3000  # nobody can lose more than that
    lose_all_in(game, YOU)
    assert page_state(game)["chips_after"] == (6000, 9000) and not page_state(game)["over"]
    game.next_hand(1)
    assert game.chips == (6000, 9000)


def test_the_next_game_starts_with_the_same_stacks(game):
    game.new_game(1, 3000, 12_000)
    lose_all_in(game, BOT)
    assert page_state(game)["games"] == [0, 1]
    game.next_hand(1)
    assert game.chips == (3000, 12_000)


def test_leaving_a_game_counts_for_nobody(game):
    act(game, "fold")
    game.new_game(1, 5000, 5000)
    state = page_state(game)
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
        assert sum(page_state(game)["chips_after"]) == you + bot
        game.next_hand(game.number)


def test_blinds_that_take_a_whole_stack_deal_the_hand_out(game):
    game.chips = (30, 9970)
    game._deal()
    state = page_state(game)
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
        assert page_state(game)["over"]
    if ending == "other stacks":
        game.new_game(game.number, 2000, 700)
        give_up(game)
    again = reopen(game)
    game.next_hand(game.number)
    assert again.chips == game.chips and again.start == game.start
    assert as_dealt(page_state(again)) == as_dealt(page_state(game))
    assert page_state(again)["games"] == [int(ending == "game over"), 0]


def test_hands_from_before_there_were_games_still_count(game, hands_file):
    """Every one of those began with full stacks, even after an all-in."""
    old = [{"button": 0, "deck": DECK[:9], "actions": [["fold", 0]]},
           {"button": 1, "deck": [*"As Ah 7c 2d Kd Qs 9h 4c 3s".split()],
            "actions": [["raise", STACK], ["call", 0]]}]
    hands_file.parent.mkdir(exist_ok=True)
    hands_file.write_text("".join(json.dumps(line) + "\n" for line in old))
    again = reopen(game)
    state = page_state(again)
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
        assert bool(page_state(game)["habits"]) == bool(learned)


# Keeping the hands

def test_the_bot_remembers_you_after_a_restart(game):
    play_hands(game, 26)
    again = reopen(game)
    before, after = page_state(game), page_state(again)
    assert len(before["results"]) == 26 and again.number == 27 and again.hand.button == YOU
    for part in ("trust", "model", "type", "type_chance", "hands", "resets"):
        assert after["read"][part] == before["read"][part]
    for part in ("results", "adjusted", "recent", "habits", "rate", "adjusted_rate"):
        assert after[part] == before[part]
    for spot, logs in game.bot.model.models["leaks"]._logs.items():
        assert np.array_equal(logs, again.bot.model.models["leaks"]._logs[spot])


def test_a_line_cut_off_by_a_crash_is_dropped(game, hands_file):
    play_hands(game, 2)
    with hands_file.open("a") as stream:
        stream.write('{"button": 1, "de')
    again = reopen(game)
    assert again.results == game.results
    act(again, "fold")
    assert len(read_hands(hands_file)) == 3


@pytest.mark.parametrize("damaged", [
    "nonsense", "[]", '{"button": 0}', '{"button": 0, "deck": ["As"], "actions": []}',
    json.dumps({"button": 0, "deck": DECK[:9], "actions": [["call", 0]]}),
    *(json.dumps({"new_game": chips}) for chips in ([0, 100], [100], [15_000, 5001], ["1", "1"])),
    *(json.dumps({"button": 0, "deck": DECK[:9], "actions": [["fold", 0]], "chips": chips})
      for chips in ([0, 5000], [15_000, 5001], [5000], 7, [5000.0, 5000], ["5000", "5000"])),
])
def test_a_damaged_line_is_named(game, hands_file, damaged):
    play_hands(game, 2)
    first, second = hands_file.read_text().splitlines()
    hands_file.write_text(f"{first}\n{damaged}\n{second}\n")
    with pytest.raises(ValueError, match="Line 2 of .*hands.jsonl is damaged"):
        read_hands(hands_file)


def test_starting_over_keeps_the_old_hands_in_another_file(game, hands_file):
    act(game, "fold")
    saved = hands_file.read_text()
    game.start_over()
    assert (game.number, game.results, game.adjusted, game.recent) == (1, [], [], [])
    assert game.bot.model.hands == 0
    assert not game.habits and not hands_file.exists()
    (old,) = hands_file.parent.iterdir()
    assert old.read_text() == saved
    game.start_over()  # with no finished hand there is nothing to keep
    assert list(hands_file.parent.iterdir()) == [old]

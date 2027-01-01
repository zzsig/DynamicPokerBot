import json
from random import Random

import numpy as np
import pytest

from pokerbot.adapting.opponent_model import OpponentModel
from pokerbot.adapting.player_types import NEAR_BASELINE
from pokerbot.game.cards import DECK
from pokerbot.game.public import PublicState
from pokerbot.game.table import CALL, CHECK, FOLD, STACK, Action, Hand
from pokerbot.measuring.luck import board_luck
from pokerbot.page import screen
from pokerbot.page.game import BOT, RECENT_HANDS, YOU, Choice
from pokerbot.page.saved_hands import read_hands
from pokerbot.page.screen import page_state
from pokerbot.page.server import PAGE
from pokerbot.strategies.strategy import Decision

from page_games import act, finish_with, play_hands, play_on
from players import make_prior


def test_the_bots_cards_stay_hidden(game):
    """The page must not hold the cards anywhere, or its source would give them away."""
    rng, seen = Random(4), set()
    for _ in range(60):
        while True:
            state = page_state(game)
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
    state = page_state(game)
    assert state["bot_cards"] == game.hand.holes[BOT]
    assert len(state["choices"]) == len(game.choices)
    game.next_hand(game.number)
    assert page_state(game)["bot_cards"] is None


def test_showdown_names_both_hands(game):
    game.hand = Hand("As Ad 7c 2d Ah Kc 7d 7h 3s".split(), YOU)
    for action in [CALL] + [CHECK] * 7:
        game.hand.act(action)
    assert page_state(game)["made"] == ["a full house", "trips"]


def test_the_turn_lists_what_is_legal(game):
    assert page_state(game)["turn"] == {"to_call": 50, "min": 200, "max": STACK}
    act(game, "fold")
    assert page_state(game)["turn"] is None and page_state(game)["won"] == -50


def test_frames_follow_the_hand(game):
    rng = Random(6)
    for _ in range(40):
        play_on(game, rng)
        hand, steps = game.hand, screen.frames(game.hand, game.chips)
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
        return screen.describe_action(state, seat, action, (STACK, STACK))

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
        return screen.describe_action(state, seat, action, chips)

    state, shove = PublicState(YOU, 3000), Action("raise", 3000)
    assert said(state, YOU, shove, (3000, 9000)) == "Raise to 3,000, all in"
    assert said(state, YOU, shove, (9000, 3000)) == "Raise to 3,000, puts the bot all in"
    assert said(state, BOT, shove, (3000, 9000)) == "Raise to 3,000, puts you all in"
    shoved = state.after_raise(YOU, 3000)
    assert said(shoved, BOT, CALL, (3000, 9000)) == "Call 2,900"
    assert said(shoved, BOT, CALL, (9000, 3000)) == "Call 2,900, all in"


def test_the_bots_decisions_are_shown_next_to_the_baseline(game):
    finish_with(game, None)
    choices = page_state(game)["choices"]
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
    shown = screen.describe_choice(Choice(hand.view(), decision, decision, CHECK), (STACK, STACK))
    assert [o["text"] for o in shown["options"]] == ["Check", "Bet 200", "Bet 9,900, all in"]


def test_the_read_says_how_far_the_play_moved(game, monkeypatch):
    assert (page_state(game)["read"]["moved"], page_state(game)["read"]["decisions"]) == (0, 0)
    monkeypatch.setattr(game.bot, "adjust", lambda view, base: Decision(
        base.actions, (0.0,) * (len(base.actions) - 1) + (1.0,), base.source))
    act(game, "call")
    # The bot has now decided, but that may hint at its cards until the hand is over.
    assert game.choices and page_state(game)["read"]["decisions"] == 0
    play_on(game, Random(1), (1, 0, 0))
    read = page_state(game)["read"]
    moves = [1 - choice.base.probabilities[-1] for choice in game.choices]
    assert read["decisions"] == len(moves)
    assert read["moved"] == pytest.approx(np.mean(moves)) and read["moved"] > 0


def test_the_read_names_the_type_you_look_like(game):
    read = page_state(game)["read"]
    assert read["model"] == "types" and read["type"] == NEAR_BASELINE and read["trust"] == 0
    play_on(game, Random(1), (0, 1, 0))
    for _ in range(12):
        game.next_hand(game.number)
        play_on(game, Random(1), (0, 1, 0))
    read, likely = page_state(game)["read"], game.bot.model.models["types"].likely()
    name = "calls nearly everything before the flop"
    assert read["type"] == name and read["type_chance"] == likely[name] > 0.3


def test_habits_are_counted_from_your_actions_only(game):
    act(game, "fold")
    (row,) = page_state(game)["habits"]
    assert (row["street"], row["facing"], row["count"]) == ("preflop", True, 1)
    assert (row["fold"], row["raise"]) == (1, 0)
    # The prior folds 40% and raises 20% whenever it can.
    assert (row["usual_fold"], row["usual_raise"]) == pytest.approx((0.4, 0.2))


def test_habits_are_averages_over_all_decisions_of_a_kind(game):
    for _ in range(3):
        act(game, "fold")  # as the button, who is asked first
        game.next_hand(game.number)
        play_on(game, Random(1), (0, 1, 0))
        game.next_hand(game.number)
    row = page_state(game)["habits"][0]
    assert (row["street"], row["facing"], row["count"]) == ("preflop", True, 3)
    assert (row["fold"], row["raise"]) == (1, 0)
    assert (row["usual_fold"], row["usual_raise"]) == pytest.approx((0.4, 0.2))


def test_the_rate_needs_some_hands():
    assert screen.rate([100] * 29) is None
    result = screen.rate([100, -50] * 50)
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
    assert screen.verdict([mean + 100, mean - 100] * (hands // 2)) == expected


def test_equal_players_are_rarely_given_a_winner():
    """The page is read after every hand, so every hand is a chance to be wrong."""
    rng, named, left_out = Random(6), 0, 0
    for _ in range(100):
        results = [rng.choice((-1, 1)) * rng.choice((50, 100, 300, 1000)) for _ in range(300)]
        seen = {screen.verdict(results[:hands]) for hands in range(30, 301, 3)}
        named += bool(seen & {"winning", "losing"})
        left_out += bool(seen - {"close"})
    assert left_out > 10 and named <= 5


def test_the_verdict_judges_the_adjusted_result(game):
    game.results, game.adjusted = [1000, 900] * 60, [-1000, -900] * 60
    assert page_state(game)["verdict"] == "losing"


def test_the_page_has_words_for_every_model():
    page = PAGE.read_text(encoding="utf-8")
    words = page[page.index("({types: "):page.index("})[model]")]
    for name in OpponentModel(make_prior()).models:
        assert f"{name}: " in words


def test_the_page_has_words_for_every_verdict():
    page = PAGE.read_text()
    for name in ("close", "ahead", "behind", "winning", "losing"):
        assert f'    {name}: "' in page


def test_only_the_last_hands_are_listed(game):
    while len(game.results) < RECENT_HANDS + 3:
        play_on(game, Random(1), (1, 0, 0))
        if len(game.results) < RECENT_HANDS + 3:
            game.next_hand(game.number)
    recent = page_state(game)["recent"]
    assert [hand["number"] for hand in recent] == list(range(RECENT_HANDS + 3, 3, -1))
    assert [hand["won"] for hand in recent] == game.results[:2:-1]


def test_the_adjusted_result_leaves_out_the_board_cards_luck(game):
    play_hands(game, 40)
    hands, state = [hand for hand, _ in read_hands(game.file)], page_state(game)
    assert state["results"] == [hand.winnings()[YOU] for hand in hands]
    assert state["adjusted"] == [round(hand.winnings()[YOU] - board_luck(hand))
                                 for hand in hands]
    assert state["adjusted"] != state["results"]
    assert state["adjusted_rate"] == screen.rate(state["adjusted"])


def test_the_adjusted_result_says_nothing_during_a_hand(game):
    """It uses the bot's cards, so it may only change once the hand is over."""
    rng = Random(9)
    before = {"adjusted": [], "adjusted_rate": None, "verdict": None}
    for number in range(1, 41):
        while not game.hand.finished:
            state = page_state(game)
            for part in ("adjusted", "adjusted_rate", "verdict"):
                assert state[part] == before[part]
            view = game.hand.view()
            act(game, "fold" if view.to_call and rng.random() < 0.2 else view.passive.kind)
        before = json.loads(json.dumps(page_state(game)))
        assert len(before["adjusted"]) == number
        game.next_hand(game.number)

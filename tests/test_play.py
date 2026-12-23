import http.client
import json
import sys
from random import Random
from threading import Thread
from urllib.request import urlopen

import numpy as np
import pytest

from pokerbot import play
from pokerbot.cards import DECK
from pokerbot.play import BOT, YOU, Choice, Game, Refused
from pokerbot.public import PublicState
from pokerbot.strategy import Decision
from pokerbot.table import CALL, CHECK, FOLD, STACK, Action, Hand
from test_opponent_model import make_prior


@pytest.fixture
def file(tmp_path):
    return tmp_path / "play" / "hands.jsonl"


@pytest.fixture
def game(stub_strategy, file):
    return Game(stub_strategy, make_prior(), file, Random(3))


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
    assert sum(game.results) == total
    assert game.bot.model.hands == 30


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
        hand, steps = game.hand, play.frames(game.hand)
        assert len(steps) == len(hand.history) + 1
        assert steps[0]["bets"] == ((50, 100) if hand.button == 0 else (100, 50))
        assert steps[-1]["stacks"] == tuple(hand.stacks)
        assert steps[-1]["pot"] == sum(hand.contributed)
        assert steps[-1]["board"] == hand.board
        assert all(step["pot"] + sum(step["stacks"]) == 2 * STACK for step in steps)
        game.next_hand(game.number)


def test_actions_are_described_as_at_a_table():
    def said(state, seat, action):
        return play.describe_action(state, seat, action)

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
    shown = play.describe_choice(Choice(hand.view(), decision, decision, CHECK))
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
    hands, state = play.read_hands(game.file), game.state()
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

def test_the_bot_remembers_you_after_a_restart(game, stub_strategy, file):
    play_hands(game, 26)
    again = Game(stub_strategy, make_prior(), file, Random(3))
    before, after = game.state(), again.state()
    assert len(before["results"]) == 26 and again.number == 27 and again.hand.button == YOU
    for part in ("trust", "model", "hands", "resets"):
        assert after["read"][part] == before["read"][part]
    for part in ("results", "adjusted", "recent", "habits", "rate", "adjusted_rate"):
        assert after[part] == before[part]
    for name, model in game.bot.model.models["habits"].counts.items():
        assert np.array_equal(model, again.bot.model.models["habits"].counts[name])


def test_a_line_cut_off_by_a_crash_is_dropped(game, stub_strategy, file):
    play_hands(game, 2)
    with file.open("a") as stream:
        stream.write('{"button": 1, "de')
    again = Game(stub_strategy, make_prior(), file, Random(3))
    assert again.results == game.results
    act(again, "fold")
    assert len(play.read_hands(file)) == 3


@pytest.mark.parametrize("damaged", [
    "nonsense", "[]", '{"button": 0}', '{"button": 0, "deck": ["As"], "actions": []}',
    json.dumps({"button": 0, "deck": DECK[:9], "actions": [["call", 0]]}),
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
def ask(game):
    server = play.make_server(game, 0)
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
    yield ask
    server.shutdown()
    server.server_close()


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
    monkeypatch.setattr(play, "GtoStrategy", lambda: stub_strategy)
    monkeypatch.setattr(play, "load_prior", lambda strategy, path: make_prior())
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


def test_a_missing_strategy_says_what_to_run(start, monkeypatch, capsys):
    def missing():
        raise FileNotFoundError("Run `python -m pokerbot.baseline` first to get the strategy")

    monkeypatch.setattr(play, "GtoStrategy", missing)
    with pytest.raises(SystemExit):
        start()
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

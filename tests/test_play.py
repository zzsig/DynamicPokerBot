import http.client
import json
import sys
from threading import Thread
from urllib.request import urlopen

import pytest

from pokerbot.page import play
from pokerbot.page.game import BOT
from pokerbot.page.server import MAX_REQUEST, Server
from pokerbot.shared import cli
from pokerbot.solving.search import SearchStrategy, Settings
from pokerbot.strategies import download
from pokerbot.strategies.stacks import AnyStack

from players import make_prior


# The server

@pytest.fixture
def ask_for():
    """Start the server for a game, and return how to ask it something."""
    servers = []

    def ask_for(game):
        server = Server(game, 0)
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
    {"hand": True, "step": 0, "kind": "fold", "raise_to": 0}, '"' + "x" * MAX_REQUEST + '"',
])
def test_bad_requests(ask, game, body):
    assert ask("POST", "/api/act", body)[0] == 400
    assert not game.hand.history


def test_a_request_of_a_wrong_length_is_refused(ask, game):
    fold = json.dumps({"hand": 1, "step": 0, "kind": "fold", "raise_to": 0})
    assert ask("POST", "/api/act", fold + " " * MAX_REQUEST)[0] == 400
    assert ask("POST", "/api/act", fold, **{"Content-Length": "-1"})[0] == 400
    assert not game.hand.history
    assert ask("POST", "/api/act", fold.ljust(MAX_REQUEST))[0] == 200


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


def test_the_switch_over_the_web(ask_for, solving):
    ask = ask_for(solving)
    status, state = ask("POST", "/api/flop-play", {"on": True})
    assert status == 200 and state["flop_play"]["on"] and solving.flop_play
    for body in ({}, {"on": 1}, {"on": "true"}, {"on": True, "hand": 1}):
        assert ask("POST", "/api/flop-play", body)[0] == 400
    assert not ask("POST", "/api/flop-play", {"on": False})[1]["flop_play"]["on"]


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

    monkeypatch.setattr(play.Server, "serve_forever", stop)

    def start(*args):
        monkeypatch.setattr(sys, "argv", ["play", *args])
        play.main()
        return opened

    return start


def test_starting_opens_the_page(start, capsys):
    (address,) = start("--port", "0")
    assert address.startswith("http://127.0.0.1:") and address in capsys.readouterr().out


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
    monkeypatch.setattr("pokerbot.solving.solver._library", None)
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

    monkeypatch.setattr(play, "Server", busy)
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

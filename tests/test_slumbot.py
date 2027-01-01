"""Playing against Slumbot, with a made-up site in its place. Nothing here goes online."""

import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from random import Random
from threading import Thread

import pytest

from conftest import StubStrategy
from pokerbot.adapting.adaptive import AdaptiveBot
from pokerbot.game.table import CALL, CHECK, FOLD, Action, BoardDealt, Hand
from pokerbot.measuring import slumbot, slumbot_site
from pokerbot.measuring.slumbot import finished_hands, read_file, report, score_all
from pokerbot.measuring.slumbot_site import (
    BOT, PAUSE, SLUMBOT, STACK, WAITS, Busy, NoAnswer, Refused, Table, post, read_actions, read_hand,
    replay, write_action,
)
from pokerbot.opponents.scripted import OPPONENTS
from pokerbot.strategies.bot import GtoBot
from pokerbot.strategies.strategy import Decision


class FakeSite:
    """Answers like Slumbot's site, with one of our scripted opponents behind it."""

    def __init__(self, opponent="solid", seed=1, show=True):
        self.opponent, self.rng, self.show = OPPONENTS[opponent](), Random(seed), show
        self.hands, self.requests, self.trouble = [], [], []

    def __call__(self, name, content):
        self.requests.append((name, content))
        if self.trouble:
            error = self.trouble.pop(0)
            if error is not None:
                raise error
        if name == "new_hand":
            self.hands.append(Hand.deal(self.rng, len(self.hands) % 2, STACK))
        else:
            assert content["token"] == f"token-{len(self.hands)}"
            self.hands[-1].act(read_actions(content["incr"])[0])
        hand = self.hands[-1]
        while not hand.finished and hand.actor == SLUMBOT:
            hand.act(self.opponent.act(hand.view(), self.rng))
        answer = {"action": self.text(hand), "board": list(hand.board),
                  "hole_cards": list(hand.holes[BOT]), "token": f"token-{len(self.hands)}"}
        if name == "new_hand":
            answer["client_pos"] = 1 if hand.button == BOT else 0
        if hand.finished:
            answer["winnings"] = hand.winnings()[BOT]
            if self.show or hand.folded is None:
                answer["bot_hole_cards"] = list(hand.holes[SLUMBOT])
        return answer

    @staticmethod
    def text(hand):
        return "".join("/" if isinstance(event, BoardDealt) else write_action(event.action)
                       for event in hand.history)


class Time:
    """A clock that only moves when somebody sleeps."""

    def __init__(self):
        self.now, self.slept = 100.0, []

    def sleep(self, seconds):
        self.now += seconds
        self.slept.append(seconds)

    def clock(self):
        return self.now


def sit_down(site, bot=None):
    time = Time()
    return Table(bot or GtoBot(StubStrategy()), site, Random(2), time.sleep, time.clock), time


def test_actions_are_read_and_written_in_the_sites_way():
    actions = [Action("raise", 200), CALL, CHECK, CHECK, Action("raise", 1050), FOLD]
    assert read_actions("b200c/kk/b1050f") == actions
    assert "".join(map(write_action, actions)) == "b200ckkb1050f"
    assert read_actions("") == []
    for wrong in ("x", "b", "b200 c", "B200"):
        with pytest.raises(ValueError):
            read_actions(wrong)


def test_a_hand_is_rebuilt_from_what_the_site_says():
    # The site's own example: the bot is the big blind and Slumbot has raised to 200.
    view = read_hand(0, ["Ac", "9d"], [], "b200").view()
    assert (view.seat, view.button, view.hole) == (BOT, SLUMBOT, ("Ac", "9d"))
    assert (view.to_call, view.pot, view.min_raise_to, view.max_raise_to) == (100, 300, 300, STACK)
    # On the turn, with the bot on the button and 200 each in the pot, Slumbot bets 400.
    view = read_hand(1, ["Ac", "9d"], ["2c", "7h", "Kd", "Ks"], "b200c/kk/b400").view()
    assert (view.seat, view.button, view.street) == (BOT, BOT, "turn")
    assert view.board == ("2c", "7h", "Kd", "Ks")
    assert (view.to_call, view.pot, view.min_raise_to) == (400, 800, 800)
    assert view.max_raise_to == STACK - 200


def test_made_up_cards_are_never_known_ones():
    hole, board = ["Ks", "As"], ["Ah", "Ad", "Ac"]  # taken from the top of the pack
    hand = read_hand(1, hole, board, "cb300c/")
    assert len({*hand.holes[0], *hand.holes[1], *hand.runout}) == 9
    assert read_hand(1, hole, board, "", ["2c", "2d"]).holes[SLUMBOT] == ("2c", "2d")


@pytest.mark.parametrize("opponent", ["solid", "always-all-in", "always-calls", "maniac"])
def test_whole_hands_end_as_on_the_site(opponent):
    site = FakeSite(opponent)
    table, _ = sit_down(site)
    saved = [json.loads(json.dumps(table.play())) for _ in range(60)]
    assert [hand["winnings"] for hand in saved] == [hand.winnings()[BOT] for hand in site.hands]
    for ours, theirs in zip(map(replay, saved), site.hands):
        assert (ours.history, ours.holes) == (theirs.history, theirs.holes)
    assert {hand["position"] for hand in saved} == {0, 1}


def test_cards_folded_unseen_are_allowed():
    table, _ = sit_down(FakeSite(show=False))
    saved = [table.play() for _ in range(60)]
    for hand, theirs in zip(saved, map(replay, saved)):
        assert (hand["theirs"] is None) == (theirs.folded is not None)


def test_requests_keep_their_distance_and_carry_the_latest_token():
    site = FakeSite()
    table, time = sit_down(site)
    times = []
    table._send = lambda name, content: times.append(time.now) or site(name, content)
    for _ in range(5):
        table.play()
    assert min(later - now for now, later in zip(times, times[1:])) >= PAUSE
    assert "token" not in site.requests[0][1]
    assert all("token" in content for _, content in site.requests[1:])


def test_a_busy_site_is_asked_again_later():
    site = FakeSite()
    table, time = sit_down(site)
    site.trouble = [None, Busy("429"), Busy("429")]
    assert "winnings" in table.play()
    assert [seconds for seconds in time.slept if seconds >= WAITS[0]] == [*WAITS[:2]]
    # The same action, and the site had not done anything yet.
    assert site.requests[1] == site.requests[2] == site.requests[3]


def test_an_action_without_an_answer_is_not_sent_twice():
    site = FakeSite("always-calls")
    table, _ = sit_down(site, GtoBot(StubStrategy(strong=(0, 0, 1), weak=(0, 0, 1))))
    site.trouble = [None, None, NoAnswer("timed out")]
    with pytest.raises(NoAnswer, match="timed out"):
        table.play()
    assert [name for name, _ in site.requests] == ["new_hand", "act", "act"]
    lost = table.unfinished
    assert lost["tried"].startswith("b") and lost["hole"] == list(site.hands[0].holes[BOT])
    assert lost["paid"] == 300  # what the bot's first raise had put in
    assert "winnings" in table.play() and table.unfinished is None
    assert site.requests[3][0] == "new_hand"


def test_a_new_hand_is_asked_for_until_the_site_is_back():
    site = FakeSite()
    table, time = sit_down(site)
    site.trouble = [NoAnswer("away")] * 3
    assert "winnings" in table.play()
    assert [seconds for seconds in time.slept if seconds >= WAITS[0]] == [*WAITS[:3]]
    site.trouble = [NoAnswer("away")] * (len(WAITS) + 1)
    with pytest.raises(NoAnswer):
        table.play()


@pytest.mark.parametrize("change, message", [
    ({"action": "b250c/", "board": ["2c", "7h", "Kd"]}, "did not play b300"),
    ({"action": "b300", "winnings": None}, "makes no sense"),  # Slumbot has not answered
    ({"action": "b300f", "winnings": 200}, "We get 100"),  # it lost its big blind
    ({"action": "b300c/", "board": []}, "makes no sense"),  # no flop
])
def test_a_site_that_disagrees_stops_the_match(change, message):
    first = {"action": "", "board": [], "hole_cards": ["As", "Ad"], "client_pos": 1}
    answers = [first, {"action": "b300c/", "board": [], **change}]
    table, _ = sit_down(lambda name, content: answers.pop(0),
                        GtoBot(StubStrategy(strong=(0, 0, 1))))
    with pytest.raises(ValueError, match=message):
        table.play()


def test_a_showdown_needs_slumbots_cards():
    saved = {"position": 1, "hole": ["As", "Ad"], "board": ["2c", "7h", "Kd", "Ks", "3c"],
             "actions": "ck/kk/kk/kk", "theirs": ["Qc", "Qd"], "winnings": 100}
    assert replay(saved).winnings() == (100, -100)
    with pytest.raises(ValueError, match="missing"):
        replay(saved | {"theirs": None})
    with pytest.raises(ValueError, match="not what the site says"):
        replay(saved | {"winnings": -100})
    with pytest.raises(ValueError, match="board"):
        replay(saved | {"board": saved["board"][:4]})


def test_a_line_that_was_cut_off_is_removed(tmp_path):
    path = tmp_path / "hands.jsonl"
    assert read_file(path) == []
    path.write_text('{"setup": {}}\n{"winnings": 100}\n{"winn')
    assert read_file(path) == [{"setup": {}}, {"winnings": 100}]
    assert path.read_text() == '{"setup": {}}\n{"winnings": 100}\n'


@pytest.fixture
def server(monkeypatch):
    """A real server on this computer that gives the answer it is told to."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            seen.append((self.path, self.headers["Content-Type"], json.loads(body)))
            status, content = answers.pop(0)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    seen, answers = [], []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(slumbot_site, "SITE", f"http://127.0.0.1:{server.server_port}/api/")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    yield seen, answers
    server.shutdown()
    server.server_close()


def test_requests_over_a_real_connection(server):
    seen, answers = server
    answers += [(200, b'{"action": ""}'), (429, b""), (503, b""), (400, b"Illegal bet"),
                (200, b"<html>"), (200, b'{"error_msg": "Hand is over"}')]
    assert post("act", {"incr": "k", "token": "t"}) == {"action": ""}
    assert seen == [("/api/act", "application/json", {"incr": "k", "token": "t"})]
    for error, message in ((Busy, "429"), (NoAnswer, "503"), (Refused, "Illegal bet"),
                           (NoAnswer, "Expecting value"), (Refused, "Hand is over")):
        with pytest.raises(error, match=message):
            post("act", {})


def run(monkeypatch, site, *arguments):
    monkeypatch.setattr(slumbot, "make_strategy", lambda args: StubStrategy())
    monkeypatch.setattr(slumbot_site, "PAUSE", 0)
    monkeypatch.setattr(slumbot, "Table", lambda bot: Table(bot, site, Random(3)))
    monkeypatch.setattr("sys.argv", ["slumbot", *map(str, arguments)])
    slumbot.main()


def test_a_match_goes_on_where_it_stopped(monkeypatch, tmp_path, capsys):
    path, site = tmp_path / "new" / "hands.jsonl", FakeSite()
    site.trouble = [None, NoAnswer("timed out")]
    run(monkeypatch, site, path, "--hands", 20, "--gaps", "nearest")
    lines = read_file(path)
    assert lines[0]["setup"]["adapt"] is False
    assert len(finished_hands(lines)) == 20
    assert [line["lost"] for line in lines if "lost" in line] == ["NoAnswer('timed out')"]
    assert sum("begun" in line for line in lines) == 21
    run(monkeypatch, site, path, "--hands", 30, "--gaps", "nearest", "--minutes", 0)
    assert read_file(path) == lines  # no time for another hand
    run(monkeypatch, site, path, "--hands", 30, "--gaps", "nearest")
    assert read_file(path)[:len(lines)] == lines
    assert len(finished_hands(read_file(path))) == 30
    out = capsys.readouterr().out
    assert "bb/100 over 30 hands" in out
    assert "1 more hands were not finished" in out
    with pytest.raises(SystemExit):
        run(monkeypatch, site, path, "--hands", 40, "--gaps", "uniform")


@pytest.mark.parametrize("error", [Refused("Illegal bet"), KeyboardInterrupt()])
def test_a_match_that_stops_in_a_hand_says_so(monkeypatch, tmp_path, error):
    path, site = tmp_path / "hands.jsonl", FakeSite("always-calls")
    monkeypatch.setattr(StubStrategy, "card_group", lambda self, hole, board: True)
    site.trouble = [None, None, error]
    with pytest.raises(type(error)):
        run(monkeypatch, site, path, "--hands", 5, "--gaps", "nearest")
    last = read_file(path)[-1]
    assert last["lost"] == repr(error) and last["paid"] >= 100 and last["hole"]
    run(monkeypatch, site, path, "--hands", 5, "--gaps", "nearest")
    assert "1 more hands were not finished" in report(read_file(path))


def test_the_report():
    start = {"begun": 1}
    hand = {"winnings": 300, "theirs": ["2c", "2d"]}
    lines = [{"setup": {}}, start, hand, start, hand | {"winnings": 100}]
    assert report(lines) == "Chips won:                    +200.0 ± 196.0 bb/100 over 2 hands"
    # One hand that was cut off, one where the machine stopped, and one that was never dealt.
    lines += [start, {"lost": "x", "hole": ["As", "Ad"], "paid": 1200}, start, start, {"lost": "x"}]
    assert "2 more hands were not finished. The bot had put at least 1,200 chips" in report(lines)
    assert "over 2 hands" in report(lines)
    lines += [start, hand]
    scores = [{"fair": 100.0}, {"fair": 100.0}]
    assert report(lines, scores).splitlines()[2:] == [
        "In the first 2 hands:",
        "  chips won:                  +200.0 ± 196.0 bb/100 over 2 hands",
        "  without most luck:          +100.0 ± 0.0 bb/100 over 2 hands"]
    scores = [score | {"plain": 130.0, "counts": counts}
              for score, counts in zip(scores, (0.9, 1.2))]
    assert report(lines, scores).splitlines()[5:] == [
        "  if it had not adapted:      +130.0 ± 0.0 bb/100 over 2 hands",
        "  what the adapting gained:    -30.0 ± 0.0 bb/100 over 2 hands",
        "  The last two are right only if this is about 1: 1.050 ± 0.294"]


def test_a_hand_that_failed_at_its_end_does_not_count():
    lines = [{"winnings": 300}, {"lost": "x", "winnings": 900}, {"begun": 1}]
    assert finished_hands(lines) == lines[:1]


def test_scores_are_worked_out_next_to_the_match(monkeypatch, tmp_path, capsys):
    path, site = tmp_path / "hands.jsonl", FakeSite()
    monkeypatch.setattr(slumbot, "BLOCK", 4)
    monkeypatch.setattr(slumbot, "commit", lambda: "older")
    options = ("--gaps", "nearest", "--workers", 2)
    run(monkeypatch, site, path, "--hands", 10, *options)
    asked = len(site.requests)
    run(monkeypatch, site, path, "--score", *options)
    setup, *scores = read_file(path.with_suffix(".scores.jsonl"))
    assert setup["commit"] == "older" and setup["setup"] == read_file(path)[0]["setup"]
    hands = finished_hands(read_file(path))
    assert [line["number"] for line in scores] == [*range(10)] and len(site.requests) == asked
    for line, saved in zip(scores, hands):
        assert line["fair"] == pytest.approx(
            slumbot.aivat.score(replay(saved), GtoBot(StubStrategy())).fair())
    assert "In the first 10 hands" in capsys.readouterr().out
    run(monkeypatch, site, path, "--hands", 13, *options)
    with path.open("a") as file:
        file.write('{"begun"')  # the match is writing at this moment
    run(monkeypatch, site, path, "--score", *options)
    assert path.read_text().endswith('{"begun"')
    after = read_file(path.with_suffix(".scores.jsonl"))[1:]
    assert after[:10] == scores and [line["number"] for line in after] == [*range(13)]
    for version, message in (("newer", "other code or settings"), (None, "copy made with git")):
        monkeypatch.setattr(slumbot, "commit", lambda: version)
        with pytest.raises(SystemExit, match=message):
            run(monkeypatch, site, path, "--score", *options)


def test_scores_need_slumbots_cards(monkeypatch, tmp_path):
    path, site = tmp_path / "hands.jsonl", FakeSite(show=False)
    run(monkeypatch, site, path, "--hands", 20, "--gaps", "nearest")
    with pytest.raises(SystemExit, match="cards are missing"):
        run(monkeypatch, site, path, "--score", "--gaps", "nearest")


@pytest.mark.parametrize("workers", [1, 3])
def test_each_hand_is_scored_by_a_bot_that_knows_the_hands_before(monkeypatch, tmp_path, workers):
    class Learner(AdaptiveBot):
        def __init__(self):
            self.strategy, self.learned = StubStrategy(), 0
            self.model = type("Model", (), {"trust": 0.0})

        def hand_over(self, record):
            self.learned += 1
            self.model.trust = self.learned / 100

        def adjust(self, view, base):
            """Checks and calls twice as often as before."""
            return Decision(base.actions, tuple(
                chance * (2 if action.kind in ("check", "call") else 1) / (1 + sum(
                    c for a, c in zip(base.actions, base.probabilities) if a.kind in ("check", "call")))
                for action, chance in zip(base.actions, base.probabilities)), base.source)

    table, _ = sit_down(FakeSite())
    hands = [table.play() for _ in range(20)]
    monkeypatch.setattr(slumbot, "BLOCK", 5)
    for count in (2, 14):  # it goes on after the second hand
        scores = score_all(Learner, hands[:count], tmp_path / "scores", {}, workers, math.inf)
    assert [line["number"] for line in scores] == [*range(14)]
    assert [line["trust"] for line in scores] == pytest.approx([i / 100 for i in range(14)])
    for line, saved in zip(scores[5:7], hands[5:]):
        reach = slumbot.aivat.score(replay(saved), GtoBot(StubStrategy())).reach
        assert line["counts"] == pytest.approx(reach / line["reach"]) != pytest.approx(1)
    assert score_all(Learner, hands, tmp_path / "scores", {}, workers, stop=0) == scores  # no more time


def test_the_adapting_bot_learns_from_every_hand_once(monkeypatch, tmp_path):
    class Learner(GtoBot):
        learned = []

        def hand_over(self, record):
            self.learned.append((record.hole, record.stack, record.shown))

    path, site = tmp_path / "hands.jsonl", FakeSite(show=False)
    monkeypatch.setattr(slumbot, "load_prior", lambda *args: None)
    monkeypatch.setattr(slumbot.AdaptiveBot, "fresh", lambda strategy, prior: Learner(strategy))
    run(monkeypatch, site, path, "--hands", 12, "--gaps", "nearest", "--adapt")
    first = [(hand.holes[BOT], STACK, None if hand.folded is not None else hand.holes[SLUMBOT])
             for hand in site.hands]
    assert Learner.learned == first
    Learner.learned.clear()
    run(monkeypatch, site, path, "--hands", 15, "--gaps", "nearest", "--adapt")
    assert Learner.learned[:12] == first and len(Learner.learned) == 15

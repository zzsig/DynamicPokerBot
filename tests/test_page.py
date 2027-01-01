"""The play page's own code, run in Node with a stand-in for the browser."""
import json
import re
import shutil
import subprocess
from random import Random

import pytest

from pokerbot.page import server
from pokerbot.page.game import Game
from pokerbot.page.screen import page_state
from pokerbot.solving.search import SearchStrategy
from pokerbot.strategies.stacks import AnyStack
from players import make_prior

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(not NODE, reason="needs Node to run the page's code")
PAGE = server.PAGE.read_text(encoding="utf-8")

# The clock only moves when the test says so, and drawTable writes the result line as the page's does.
BROWSER = """
const parts = {}, $ = id => parts[id] ??= {textContent: ""};
const THINKING_MS = 500, seen = {};
let busy = false, state = {won: null}, timer = null;
const setTimeout = (call, ms) => { timer = {call, ms}; return timer; };
const clearTimeout = old => { if (timer === old) timer = null; };
const pass = ms => { if (timer && ms >= timer.ms) { timer.call(); timer = null; } };
const drawTable = () => { $("result").textContent = ""; };
const drawControls = () => {}, drawPanels = () => {};
const show = async next => { state = next; drawTable(); pass(10000); seen.shown = $("result").textContent; };
const fetch = async () => {
  pass(WAIT);
  seen.waiting = $("result").textContent;
  if (LOST) throw new Error("no server");
  return {ok: true, json: async () => ({frames: []})};
};
"""


def run_node(*parts):
    run = subprocess.run([NODE, "-e", "\n".join(parts)], capture_output=True, text=True, timeout=30)
    assert not run.stderr
    return json.loads(run.stdout)


@pytest.mark.parametrize("path, wait, lost, waiting", [
    ("/api/act", 600, False, "The bot is thinking\u2026"),
    ("/api/next", 600, False, "The bot is thinking\u2026"),
    ("/api/act", 600, True, "The bot is thinking\u2026"),
    ("/api/act", 100, False, ""),
    ("/api/act", 100, True, ""),
    ("/api/reveal", 600, False, ""),
])
def test_a_slow_answer_is_explained_until_it_comes(path, wait, lost, waiting):
    send = re.search(r"^async function send\(.*?^}$", PAGE, re.S | re.M).group()
    seen = run_node(
        f"const WAIT = {wait}, LOST = {json.dumps(lost)};", BROWSER, send,
        f'send("{path}", {{}}).then(() => {{ pass(10000); console.log(JSON.stringify('
        '{...seen, after: $("result").textContent, error: $("error").textContent, busy})); });')
    assert seen["waiting"] == waiting
    assert seen.get("shown", "") == seen["after"] == "" and not seen["busy"]
    assert bool(seen["error"]) == lost


# Enough of a browser to run all of the page's code with answers from the server that a test chose.
WHOLE_BROWSER = """
class Node {
  constructor() { this.children = []; this.style = {}; this.words = ""; this.classList = {add() {}, toggle() {}, remove() {}}; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; this.words = ""; }
  setAttribute() {}
  get rows() { return this.children; }
  get textContent() { return this.words + this.children.map(child => child.textContent ?? child).join("|"); }
  set textContent(words) { this.words = words; this.children = []; }
  get id() { return this.name; }
  set id(name) { this.name = name; parts[name] = this; }
}
const parts = {}, sent = [];
const document = {getElementById: id => parts[id] ??= new Node(), createElement: () => new Node(),
                  createElementNS: () => new Node(), addEventListener() {}};
const window = {addEventListener() {}};
const fetch = async (path, asked) => {
  if (asked) sent.push([path, JSON.parse(asked.body)]);
  return {ok: true, json: async () => STATE};
};
"""


def run_page(state, then):
    """What `then` gives after the page has shown this state."""
    script = re.search(r"<script>(.*)</script>", PAGE, re.S).group(1)
    return run_node(f"const STATE = {json.dumps(state)};", WHOLE_BROWSER, script,
                    f"setTimeout(async () => console.log(JSON.stringify(await (async () => {{ {then} }})())), 20);")


@pytest.fixture
def game(stub_strategy, tmp_path):
    strategy = SearchStrategy(AnyStack(stub_strategy))
    return Game(strategy, make_prior(), tmp_path / "hands.jsonl", Random(3))


@pytest.fixture
def state(game):
    return page_state(game)


@pytest.mark.parametrize("on", [True, False])
def test_the_switch_sends_what_was_chosen(state, on):
    state["flop_play"]["on"] = state["flop_play"]["now"] = not on
    before, sent = run_page(state, 'const before = $("flop-play").checked; $("flop-play").checked = '
                            f'{json.dumps(on)}; await $("flop-play").onchange(); return [before, sent];')
    assert before == (not on)
    assert sent == [["/api/flop-play", {"on": on}]]


@pytest.mark.parametrize("possible", [True, False])
def test_the_switch_is_hidden_where_it_cannot_work(state, possible):
    state["flop_play"]["possible"] = possible
    shown = run_page(state, 'return $("flop-play-part").style.display;')
    assert shown == ("" if possible else "none")


@pytest.mark.parametrize("on, now, over, start", [
    (False, False, False, "The bot would work out the flop"),
    (True, True, False, "The bot works out the flop"),
    (True, False, False, "This hand has its flop already, so this starts with the next one."),
    (False, True, False, "This hand has its flop already, so this stops with the next one."),
    (True, False, True, "The bot works out the flop"),
])
def test_the_switch_says_when_it_starts_and_stops(game, on, now, over, start):
    if over:
        game.act(game.number, len(game.hand.history), "fold", 0)
    state = page_state(game)
    state["flop_play"].update(on=on, now=now)
    note = run_page(state, 'return $("flop-play-note").textContent;')
    assert note.startswith(start)
    assert ("down to 10 big blinds" in note) == on


def test_a_decision_without_a_standard_shows_a_dash(state):
    option = {"text": "Check", "played": 0.25, "chosen": True}
    state["choices"] = [{"street": "preflop", "options": [option | {"usual": 0.5}]}]
    look = 'return [$("choice-0").textContent, $("review-note").textContent];'
    row, note = run_page(state, look)
    assert row.endswith("Check (chosen)|50%|25%") and "no standard" not in note
    state["choices"][0]["options"][0]["usual"] = None
    row, note = run_page(state, look)
    assert row.endswith("Check (chosen)|\u2013|25%") and "no standard" in note

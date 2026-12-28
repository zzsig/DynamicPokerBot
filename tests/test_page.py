"""The play page's own code, run in Node with a stand-in for the browser."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from pokerbot import play

NODE = shutil.which("node")
PAGE = (Path(play.__file__).parent / "play.html").read_text(encoding="utf-8")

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


@pytest.mark.skipif(not NODE, reason="needs Node to run the page's code")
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
    program = "\n".join((
        f"const WAIT = {wait}, LOST = {json.dumps(lost)};", BROWSER, send,
        f'send("{path}", {{}}).then(() => {{ pass(10000); console.log(JSON.stringify('
        '{...seen, after: $("result").textContent, error: $("error").textContent, busy})); });'))
    run = subprocess.run([NODE, "-e", program], capture_output=True, text=True, timeout=30)
    assert not run.stderr
    seen = json.loads(run.stdout)
    assert seen["waiting"] == waiting
    assert seen.get("shown", "") == seen["after"] == "" and not seen["busy"]
    assert bool(seen["error"]) == lost


@pytest.mark.skipif(not NODE, reason="needs Node to run the page's code")
@pytest.mark.parametrize("on, now, over, start", [
    (False, False, False, "The bot would work out the flop"),
    (True, True, False, "The bot works out the flop"),
    (True, False, False, "This hand has its flop already, so this starts with the next one."),
    (False, True, False, "This hand has its flop already, so this stops with the next one."),
    (True, False, True, "The bot works out the flop"),
])
def test_the_switch_says_when_it_starts_and_stops(on, now, over, start):
    text = re.search(r"^function flopPlayText\(.*?^}$", PAGE, re.S | re.M).group()
    given = json.dumps({"on": on, "now": now, "smallest_stack": 1000})
    run = subprocess.run([NODE, "-e", f"{text}\nconsole.log(flopPlayText({given}, {json.dumps(over)}))"],
                         capture_output=True, text=True, timeout=30)
    assert run.stdout.startswith(start)
    assert ("down to 10 big blinds" in run.stdout) == on

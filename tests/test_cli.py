import json
import sys
from collections import Counter

import pytest

from conftest import StubStrategy
from pokerbot import __main__ as cli
from pokerbot import baseline


@pytest.fixture
def run(monkeypatch, capsys):
    monkeypatch.setattr(cli, "GtoStrategy", lambda gaps: StubStrategy())

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["pokerbot", *args])
        cli.main()
        return capsys.readouterr().out

    return run


def test_match_against_everyone(run):
    output = run("match", "--hands", "8", "--workers", "1")
    assert all(name in output for name in [*cli.OPPONENTS, "itself"])


def test_saved_results_can_be_recomputed(run, tmp_path):
    from pokerbot.match import summarize

    common = ["--hands", "8", "--seed", "5", "--workers", "1", "--save", str(tmp_path)]
    run("match", "--opponent", "maniac", *common)
    run("attack", *common)
    for name in ("match-maniac", "attack-from-preflop"):
        saved = json.loads((tmp_path / f"{name}.json").read_text())
        result = summarize(saved["chips_per_hand_by_pair"], 2)
        assert (saved["big_blinds_per_100"], saved["margin_95"]) == (result.rate, result.margin)
        assert (saved["hands"], saved["seed"]) == (8, 5)


def test_attack(run):
    assert "over 4 hands" in run("attack", "--hands", "4", "--workers", "1")


def test_watch(run):
    output = run("watch", "--hands", "2", "--opponent", "always-calls")
    assert "Hand 2" in output and output.count("Bot's result") == 2


def test_too_few_hands(run):
    with pytest.raises(SystemExit):
        run("match", "--hands", "2")


def test_describe_sources():
    counts = Counter({("river", "exact"): 9, ("river", "rule"): 1, ("flop", "exact"): 5})
    assert cli.describe_sources(counts) == "river: rule 10.0%"
    assert "own row" in cli.describe_sources(Counter({("flop", "exact"): 5}))


def test_download_command(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(baseline, "fetch_source", lambda data: calls.append("code"))
    monkeypatch.setattr(baseline, "prepare", lambda data, workers: calls.append("all"))
    for extra in (["--code-only"], []):
        monkeypatch.setattr(sys, "argv", ["baseline", "--data", str(tmp_path), *extra])
        baseline.main()
    assert calls == ["code", "all"]

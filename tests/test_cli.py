import json
import sys
from collections import Counter

import pytest

from conftest import StubStrategy
from pokerbot import __main__ as cli
from pokerbot import baseline
from pokerbot.search import SearchStrategy, Settings


options = []


def make_stub(**chosen):
    options.append(chosen)
    return StubStrategy()


@pytest.fixture
def run(monkeypatch, capsys):
    monkeypatch.setattr(cli, "GtoStrategy", make_stub)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["pokerbot", *args])
        cli.main()
        return capsys.readouterr().out

    return run


def test_match_against_everyone(run):
    output = run("match", "--hands", "8", "--workers", "1")
    assert all(name in output for name in cli.OPPONENT_NAMES)


def test_playing_itself_uses_the_same_strategy(monkeypatch):
    made = []

    def make(**chosen):
        made.append(chosen)
        return StubStrategy()

    monkeypatch.setattr(cli, "GtoStrategy", make)
    bot = cli.GtoBot(StubStrategy())
    assert cli.make_opponent("itself", bot).strategy is bot.strategy and not made
    assert isinstance(cli.make_opponent("original", bot), cli.GtoBot)
    assert isinstance(cli.make_opponent("default-bot", bot), cli.GtoBot)
    assert made == [{"gaps": "uniform"}, {}]
    for name, kind in cli.OPPONENTS.items():
        assert type(cli.make_opponent(name, bot)) is type(kind())


def test_saved_results_can_be_recomputed(run, tmp_path):
    from pokerbot.match import summarize

    common = ["--hands", "8", "--seed", "5", "--workers", "1", "--save", str(tmp_path)]
    run("match", "--opponent", "maniac", *common)
    run("attack", *common)
    for name in ("match-maniac", "attack-from-preflop"):
        name += "-nearest-keep-seed-5"
        saved = json.loads((tmp_path / f"{name}.json").read_text())
        result = summarize(saved["chips_per_hand_by_pair"], 2)
        assert (saved["big_blinds_per_100"], saved["margin_95"]) == (result.rate, result.margin)
        assert saved["strategy_sha256"] == {"meta.json": "stub"}
        assert (saved["hands"], saved["seed"]) == (8, 5)


@pytest.mark.parametrize("command", ["match", "attack", "watch"])
def test_options_reach_the_strategy(run, tmp_path, command):
    options.clear()
    extra = [] if command == "watch" else ["--save", str(tmp_path), "--workers", "1"]
    run(command, "--hands", "4", "--gaps", "uniform", "--thin-raises", "strong", *extra)
    assert options[0] == {"gaps": "uniform", "thin_raises": "strong"}
    options.clear()
    run(command, "--hands", "4")
    assert options[0] == {"gaps": "nearest", "thin_raises": "keep"}
    for file in tmp_path.iterdir():
        assert json.loads(file.read_text())["thin_raises"] == "strong"


@pytest.mark.parametrize("command", ["match", "attack", "watch"])
def test_trained_option(run, monkeypatch, tmp_path, command):
    folders = []
    monkeypatch.setattr(cli, "TrainedStrategy",
                        lambda folder: folders.append(folder) or StubStrategy())
    options.clear()
    folder, results = tmp_path / "ours", tmp_path / "results"
    extra = ["--opponent", "default-bot"] if command != "attack" else []
    extra += ["--save", str(results), "--workers", "1"] if command != "watch" else []
    run(command, "--hands", "4", "--trained", str(folder), *extra)
    assert folders == [folder]
    # The opponent still plays the published strategy.
    assert options == ([{}] if command != "attack" else [])
    if command != "watch":
        file, = results.iterdir()
        assert "-trained-ours-seed-1" in file.name
        saved = json.loads(file.read_text())
        assert saved["trained"] == str(folder) and "gaps" not in saved


@pytest.mark.parametrize("option", [("--gaps", "uniform"), ("--thin-raises", "strong")])
def test_trained_refuses_options_it_would_ignore(run, option, capsys):
    with pytest.raises(SystemExit):
        run("watch", "--trained", "ours", *option)
    assert "only work with the published strategy" in capsys.readouterr().err


def test_solve_option(run, tmp_path, monkeypatch):
    quick = Settings(turn_rounds=1, turn_cards=1, river_rounds=1)
    monkeypatch.setattr(cli, "SearchStrategy", lambda base: SearchStrategy(base, quick))
    common = ["match", "--hands", "4", "--opponent", "always-calls", "--workers", "1",
              "--save", str(tmp_path)]
    assert "solved" not in run(*common)
    assert "river: solved 100.0%" in run(*common, "--solve")
    names = {file.stem: json.loads(file.read_text())["solve"] for file in tmp_path.iterdir()}
    assert names == {"match-always-calls-nearest-keep-seed-1": False,
                     "match-always-calls-nearest-keep-solve-seed-1": True}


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

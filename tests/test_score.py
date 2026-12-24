import json
import sys

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot import calibrate, cli, score
from pokerbot.adaptive import AdaptiveBot
from pokerbot.opponents import GtoBot
from pokerbot.score import BLOCK, play, report, versions, windows
from pokerbot.sessions import play_session
from pokerbot.weak import PRACTICE
from test_opponent_model import make_prior

TWO = {name: PRACTICE[name] for name in ("station", "nit")}


def bots(strategy):
    return {"baseline": lambda: GtoBot(strategy),
            "adapting": lambda: AdaptiveBot.fresh(strategy, make_prior())}


def test_play_averages_blocks_of_the_same_sessions(stub_strategy):
    results = play(bots(stub_strategy), TWO, sessions=2, deals=100, seed=5)
    assert list(results) == ["station", "nit"]
    for name, played in results.items():
        assert played["baseline"].shape == played["adapting"].shape == (2, 2)
        for index in range(2):
            deals = play_session(lambda: GtoBot(stub_strategy),
                                 lambda: TWO[name].meet(f"{name}-5-{index}"), 100, 5, index)
            assert played["baseline"][index].tolist() == pytest.approx(
                [deals[:BLOCK].mean(), deals[BLOCK:].mean()])
    assert (results["station"]["adapting"] != results["station"]["baseline"]).any()


def test_workers_and_other_players_change_nothing(stub_strategy):
    alone = play(bots(stub_strategy), {"nit": TWO["nit"]}, 2, 50, 5)
    shared = play(bots(stub_strategy), TWO, 2, 50, 5, workers=2)
    assert np.array_equal(alone["nit"]["adapting"], shared["nit"]["adapting"])
    other = play(bots(stub_strategy), {"nit": TWO["nit"]}, 2, 50, 6)
    assert not np.array_equal(alone["nit"]["baseline"], other["nit"]["baseline"])


def test_windows_start_at_the_first_hand():
    chips = np.array([[10, 20, 0, 0, 0, 0], [30, 40, 0, 0, 0, 0]], dtype=float)
    assert [part.rate for part in windows(chips)] == pytest.approx([20, 25, 25 / 3])
    assert len(windows(chips[:, :2])) == 2 and len(windows(chips[:, :1])) == 1


def test_report_gives_the_gain_and_the_average():
    flat = np.ones((3, 6))
    results = {"a": {"baseline": flat * 10, "adapting": flat * 40},
               "b": {"baseline": flat * -20, "adapting": flat * 0}}
    lines = report(results).splitlines()
    assert "50 hands" in lines[0] and "100 hands" in lines[0] and "300 hands" in lines[0]
    assert [line for line in lines if "over" in line][0].split()[3] == "+30.0"
    average = lines[lines.index("average of 2") + 1:]
    assert "-5.0" in average[0] and "+20.0" in average[1] and "+25.0" in average[2]
    alone = report({"a": {"baseline": flat}})
    assert "average" not in alone and "over" not in alone
    assert "300 hands" not in report({"a": {"baseline": flat[:, :2]}})


def test_the_average_keeps_sessions_as_the_unit():
    # Both players do equally well on a session's cards, so two of them say no more than one.
    chips = np.array([[1.0] * 6, [3.0] * 6, [8.0] * 6])
    one = report({"a": {"baseline": chips}}).splitlines()[2]
    both = report({"a": {"baseline": chips}, "b": {"baseline": chips}}).splitlines()
    assert both[-1] == one


# Command line


@pytest.fixture
def run(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "GtoStrategy", lambda gaps: StubStrategy(gaps=gaps))
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    prior = make_prior()
    prior.fingerprint = calibrate.fingerprint(StubStrategy())
    prior.save(calibrate.prior_path())

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["score", *map(str, args)])
        score.main()
        return capsys.readouterr().out

    return run


SMALL = ("--player", "nit", "--player", "station", "--sessions", 2, "--deals", 50, "--workers", 1)


def test_scores_can_be_saved_and_compared(run, tmp_path):
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    output = run(*SMALL, "--save", old)
    assert "nit" in output and "adapting over baseline" in output and "average of 2" in output
    assert run("--report", old) == output
    saved = json.loads(old.read_text())
    assert (saved["set"], saved["seed"], saved["deals"], saved["sessions"]) == (
        "practice", 1, 50, 2)
    rows = saved["chips_per_hand_by_session_and_block"]
    rows["nit"]["adapting"] = [[value + 10 for value in row] for row in rows["nit"]["adapting"]]
    new.write_text(json.dumps(saved))
    compared = run("--report", new, "--over", old).splitlines()
    gain = next(line for line in compared if "new over old" in line)
    assert "+10.0 ± 0.0" in gain


@pytest.mark.parametrize("key, value", [("seed", 2), ("people", "others"), ("deals", 100),
                                        ("sessions", 3), ("set", "final")])
def test_results_on_other_hands_are_not_compared(run, tmp_path, key, value):
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    run(*SMALL, "--save", old)
    new.write_text(json.dumps(json.loads(old.read_text()) | {key: value}))
    with pytest.raises(ValueError, match=key):
        versions(new, old)


def test_different_players_are_not_compared(run, tmp_path):
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    run(*SMALL, "--save", old)
    run(*SMALL[2:], "--save", new)
    with pytest.raises(ValueError, match="different players"):
        versions(new, old)


def test_people_version_follows_the_set():
    assert score.people_version("practice") != score.people_version("final")


@pytest.mark.parametrize("args", [
    ("--sessions", 1), ("--over", "x.json"), ("--player", "final-1"), ("--deals", 75),
    ("--set", "final", "--player", "nit")])
def test_bad_options(run, args):
    with pytest.raises(SystemExit):
        run(*args)


def test_one_bot_and_the_final_set(run):
    output = run("--set", "final", "--player", "final-1", *SMALL[4:], "--bots", "baseline")
    assert "final-1" in output and "adapting" not in output

import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot import calibrate, cli, score, weak
from pokerbot.adaptive import AdaptiveBot, AdaptSettings
from pokerbot.opponent_model import LearningSettings
from pokerbot.opponents import GtoBot
from pokerbot.score import BLOCK, play, report, versions, windows
from pokerbot.sessions import play_session
from pokerbot.table import STACK
from pokerbot.weak import PRACTICE
from test_opponent_model import make_prior

TWO = {name: PRACTICE[name] for name in ("station", "nit")}


def bots(strategy):
    return {"baseline": lambda: GtoBot(strategy),
            "adapting": lambda: AdaptiveBot.fresh(strategy, make_prior())}


def test_play_averages_blocks_of_the_same_sessions(stub_strategy):
    station = {"station": TWO["station"]}
    played = play(bots(stub_strategy), station, sessions=2, deals=100, seed=5)["station"]
    assert played["baseline"].shape == played["adapting"].shape == (2, 2)
    for index in range(2):
        deals = play_session(lambda: GtoBot(stub_strategy),
                             lambda: station["station"].meet(f"station-5-{index}"), 100, 5, index)
        assert played["baseline"][index].tolist() == pytest.approx(
            [deals[:BLOCK].mean(), deals[BLOCK:].mean()])
    assert (played["adapting"] != played["baseline"]).any()


def test_workers_and_other_players_change_nothing(stub_strategy):
    baseline = {"baseline": lambda: GtoBot(stub_strategy)}
    alone = play(baseline, {"nit": TWO["nit"]}, 2, 50, 5)
    shared = play(baseline, TWO, 2, 50, 5, workers=2)
    assert list(shared) == ["station", "nit"]
    assert np.array_equal(alone["nit"]["baseline"], shared["nit"]["baseline"])
    other = play(baseline, {"nit": TWO["nit"]}, 2, 50, 6)
    assert not np.array_equal(alone["nit"]["baseline"], other["nit"]["baseline"])


def test_windows_start_at_the_first_hand():
    chips = np.array([[10, 20, 0, 0, 0, 0], [30, 40, 0, 0, 0, 0]], dtype=float)
    assert [part.rate for part in windows(chips)] == pytest.approx([20, 25, 25 / 3])
    assert [part.hands for part in windows(chips)] == [200, 400, 1200]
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


def test_report_shows_whether_one_player_brings_the_gain():
    # "big" gains the most, and "late" differs so much at first that its gain only shows later.
    noise = np.array([[-1.0], [0.0], [1.0]])
    gains = {"big": 90 + noise * np.ones(6), "small": 5 + noise * np.ones(6),
             "late": [-20, 60, 60, 60, 60, 60] + noise * [20, 0, 0, 0, 0, 0],
             "worse": -20 + noise * np.ones(6)}
    results = {name: {"baseline": np.zeros((3, 6)), "adapting": gain}
               for name, gain in gains.items()}
    lines = report(results).splitlines()
    rest = lines[lines.index("average without big") + 1]
    assert rest.split()[3::3] == ["-11.7", "+1.7", "+10.6"]
    more, less = lines[-2:]
    assert lines[-3] == "players of 4 that adapting wins"
    assert more.split()[-3:] == ["2", "2", "3"] and less.split()[-3:] == ["1", "1", "1"]
    del results["late"], results["worse"]
    assert "without" not in report(results)
    assert "without" not in report({name: {"baseline": np.zeros((3, 6))} for name in gains})


def test_the_average_keeps_sessions_as_the_unit():
    # Both players do equally well on a session's cards, so two of them say no more than one.
    chips = np.array([[1.0] * 6, [3.0] * 6, [8.0] * 6])
    one = report({"a": {"baseline": chips}}).splitlines()[2]
    both = report({"a": {"baseline": chips}, "b": {"baseline": chips}}).splitlines()
    assert both[-1] == one


def test_reachable_meets_new_people_and_averages_them(monkeypatch):
    met = []

    def attack_hand(attacker, seed, index):
        met.append((attacker.strategy.person.habits, seed, index))
        return 100.0 if attacker.strategy.person.habits.calls_with < 0.2 else 20.0 + index % 2

    monkeypatch.setattr(score, "attack_hand", attack_hand)
    results = score.reachable(TWO, 6, seed=9)
    assert [result.hands for result in results.values()] == [6, 6, 12]
    assert [result.rate for result in results.values()] == pytest.approx([100, 20.5, 60.25])
    assert len({habits for habits, *_ in met}) == 6 and {seed for _, seed, _ in met} == {9}
    assert [index for *_, index in met] == [0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5]


def test_reachable_is_the_same_with_more_workers():
    assert score.reachable(TWO, 4, 1) == score.reachable(TWO, 4, 1, workers=2)


# Command line


@pytest.fixture
def run(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "GtoStrategy", lambda gaps: StubStrategy(gaps=gaps))
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    prior = make_prior()
    prior.fingerprint = calibrate.fingerprint(StubStrategy())
    prior.save(calibrate.prior_path())

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["score", "--gaps", "nearest", *map(str, args)])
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
    assert saved["adapt_settings"] == asdict(AdaptSettings())
    assert saved["learning_settings"] == asdict(LearningSettings())
    rows = saved["chips_per_hand_by_session_and_block"]
    rows["nit"]["adapting"] = [[value + 10 for value in row] for row in rows["nit"]["adapting"]]
    new.write_text(json.dumps(saved))
    compared = run("--report", new, "--over", old).splitlines()
    gain = next(line for line in compared if "new over old" in line)
    assert "+10.0 ± 0.0" in gain


def save_made_up(path, *names):
    chips = np.ones((2, 1))
    score.save(path, {name: {"baseline": chips, "adapting": 2 * chips} for name in names},
               set="practice", seed=1, deals=50, sessions=2)


@pytest.mark.parametrize("key, value", [("seed", 2), ("people", "others"), ("deals", 100),
                                        ("sessions", 3), ("set", "final"), ("stack", 2500)])
def test_results_on_other_hands_are_not_compared(tmp_path, key, value):
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    save_made_up(old, "nit", "station")
    new.write_text(json.dumps(json.loads(old.read_text()) | {key: value}))
    with pytest.raises(ValueError, match=key):
        versions(new, old)


def test_results_from_before_there_were_stacks_had_the_full_one(tmp_path):
    save_made_up(tmp_path / "old.json", "nit")
    details = json.loads((tmp_path / "old.json").read_text())
    (tmp_path / "new.json").write_text(json.dumps(details | {"stack": STACK}))
    assert versions(tmp_path / "new.json", tmp_path / "old.json")


def test_other_stacks(run, tmp_path, monkeypatch):
    stacks, meet = [], score.play_session
    monkeypatch.setattr(score, "play_session", lambda *args: stacks.append(args[-1]) or meet(*args))
    saved = tmp_path / "short.json"
    run(*SMALL, "--stack", 25, "--save", saved)
    assert set(stacks) == {2500} and json.loads(saved.read_text())["stack"] == 2500


def test_different_players_are_not_compared(tmp_path):
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    save_made_up(old, "nit", "station")
    save_made_up(new, "nit")
    with pytest.raises(ValueError, match="different players"):
        versions(new, old)


def test_people_version_follows_the_code_but_not_its_comments(monkeypatch, tmp_path):
    before = score.people_version("practice")
    assert before == score.people_version("practice") == score.people_version("casual")
    assert len({before, score.people_version("extreme"), score.people_version("final")}) == 3
    code, copy = Path(weak.__file__).read_text(), tmp_path / "weak.py"
    monkeypatch.setattr(weak, "__file__", str(copy))
    for text, same in ((code + "\n# a comment\n", True), (code.replace("  # ", "  # So: "), True),
                       (code.replace("NO_HOPE = 0.18", "NO_HOPE = 0.19"), False)):
        assert text != code
        copy.write_text(text)
        assert (score.people_version("practice") == before) == same


@pytest.mark.parametrize("args", [
    ("--sessions", 1), ("--over", "x.json"), ("--player", "final-41"), ("--deals", 75),
    ("--set", "final", "--player", "nit"), ("--reachable", 2), ("--stack", 0), ("--stack", 101),
    ("--reachable", 4, "--stack", 25)])
def test_bad_options(run, args):
    with pytest.raises(SystemExit):
        run(*args)


def test_reachable_needs_no_strategy(run, monkeypatch):
    monkeypatch.setattr(score, "make_strategy", None)
    output = run("--player", "nit", "--reachable", 4, "--workers", 1)
    assert output.startswith("nit") and "over 4 hands" in output


def test_the_casual_player_has_no_mistake_of_its_own(run):
    assert score.SETS["casual"]["casual"].habits == weak.AVERAGE
    assert "casual" in run("--set", "casual", *SMALL[4:])


def test_the_extreme_set(run):
    output = run("--set", "extreme", "--player", "extreme-2", *SMALL[4:])
    assert "extreme-2" in output and "adapting over baseline" in output


def test_one_bot_and_the_final_set(run):
    output = run("--set", "final", "--player", "final-41", *SMALL[4:], "--bots", "baseline")
    assert "final-41" in output and "adapting" not in output

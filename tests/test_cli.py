import json
import sys
from collections import Counter
from dataclasses import asdict, replace

import pytest

from conftest import StubStrategy
from pokerbot import __main__ as cli
from pokerbot import baseline, calibrate, download
from pokerbot import cli as shared
from pokerbot.adaptive import AdaptSettings
from pokerbot.attack import Attacker, measure
from pokerbot.match import Result
from pokerbot.mislead import HABITS
from pokerbot.search import SearchStrategy, Settings
from pokerbot.stacks import AnyStack


# The published strategies that a test made, and the folders of our own.
options, folders = [], []
OURS = f"trained-{download.NAME}"  # what the default strategy is called in file names


def make_stub(**chosen):
    options.append(chosen)
    return StubStrategy()


def make_trained(folder):
    folders.append(folder)
    return StubStrategy()


@pytest.fixture
def run(monkeypatch, tmp_path, capsys):
    # Without this, the real strategy would be played where it has been downloaded.
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path / "data"))
    for module in (cli, shared):
        monkeypatch.setattr(module, "GtoStrategy", make_stub)
    monkeypatch.setattr(shared, "TrainedStrategy", make_trained)
    monkeypatch.setattr(download, "is_ready", lambda: True)
    options.clear()
    folders.clear()

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["pokerbot", *args])
        cli.main()
        return capsys.readouterr().out

    return run


def test_match_against_everyone(run):
    output = run("match", "--hands", "8", "--workers", "1")
    played = {line.split()[0] for line in output.splitlines() if "bb/100" in line}
    # The two that need another download are only played when asked for.
    assert played == set(cli.OPPONENT_NAMES) - {"published", "original"} and not options


@pytest.mark.parametrize("name", ["published", "original"])
def test_match_against_the_published_strategy(run, name):
    assert name in run("match", "--hands", "4", "--opponent", name, "--workers", "1")
    assert len(options) == 1


def test_playing_itself_uses_the_same_strategy(monkeypatch):
    made = []

    def make(**chosen):
        made.append(chosen)
        return StubStrategy()

    monkeypatch.setattr(cli, "GtoStrategy", make)
    strategy = StubStrategy()
    assert cli.make_opponent("itself", strategy).strategy is strategy and not made
    assert isinstance(cli.make_opponent("original", strategy), cli.GtoBot)
    assert isinstance(cli.make_opponent("published", strategy), cli.GtoBot)
    assert made == [{"gaps": "uniform"}, {}]
    for name, kind in cli.OPPONENTS.items():
        assert type(cli.make_opponent(name, strategy)) is type(kind())


def test_saved_results_can_be_recomputed(run, tmp_path):
    from pokerbot.match import summarize

    common = ["--hands", "8", "--seed", "5", "--workers", "1", "--save", str(tmp_path)]
    run("match", "--opponent", "maniac", *common)
    run("attack", *common)
    for name in ("match-maniac", "attack-from-preflop"):
        name += f"-{OURS}-seed-5"
        saved = json.loads((tmp_path / f"{name}.json").read_text())
        result = summarize(saved["chips_per_hand_by_pair"], 2)
        assert (saved["big_blinds_per_100"], saved["margin_95"]) == (result.rate, result.margin)
        assert saved["strategy_sha256"] == {"meta.json": "stub"}
        assert (saved["hands"], saved["seed"]) == (8, 5)


@pytest.mark.parametrize("command", ["match", "attack", "watch"])
def test_options_reach_the_strategy(run, tmp_path, command):
    extra = [] if command == "watch" else ["--save", str(tmp_path), "--workers", "1"]
    run(command, "--hands", "4", "--gaps", "uniform", *extra)
    run(command, "--hands", "4", "--published")
    assert options == [{"gaps": "uniform"}, {"gaps": "nearest"}] and not folders
    for file in tmp_path.iterdir():
        assert json.loads(file.read_text())["gaps"] == "uniform"


@pytest.mark.parametrize("command", ["match", "attack", "watch"])
def test_without_options_it_plays_the_strategy_that_we_trained(run, monkeypatch, tmp_path, command):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    run(command, "--hands", "4")
    assert folders == [tmp_path / download.NAME] and not options


def test_without_the_download_it_says_what_to_run(run, monkeypatch):
    monkeypatch.setattr(download, "is_ready", lambda: False)
    with pytest.raises(FileNotFoundError, match="pokerbot.download"):
        run("watch")
    run("watch", "--trained", "ours", "--hands", "1")  # this needs no download


@pytest.mark.parametrize("command", ["match", "attack", "watch"])
def test_trained_option(run, tmp_path, command):
    folder, results = tmp_path / "ours", tmp_path / "results"
    extra = ["--opponent", "published"] if command != "attack" else []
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


@pytest.mark.parametrize("published", [["--gaps", "uniform"], ["--published"]])
def test_trained_refuses_the_option_it_would_ignore(run, capsys, published):
    with pytest.raises(SystemExit):
        run("watch", "--trained", "ours", *published)
    assert "not allowed with" in capsys.readouterr().err


def test_a_missing_opponent_strategy_is_noticed_before_playing(run, monkeypatch, capsys):
    def missing(**_):
        raise FileNotFoundError("get the strategy first")

    monkeypatch.setattr(cli, "GtoStrategy", missing)
    with pytest.raises(FileNotFoundError, match="get the strategy first"):
        run("match", "--opponent", "published", "--hands", "4", "--workers", "1")
    assert not capsys.readouterr().out


@pytest.mark.parametrize("rate, words", [(5.0, "can lose at least"), (-5.0, "found no way to win")])
def test_attack_says_who_won(run, monkeypatch, rate, words):
    monkeypatch.setattr(cli, "measure", lambda *_: (Result(rate, 1.0, 4), []))
    assert words in run("attack", "--hands", "4")


def test_solve_option(run, tmp_path, monkeypatch):
    quick = Settings(turn_rounds=1, turn_cards=1, river_rounds=1)
    monkeypatch.setattr(shared, "SearchStrategy", lambda base: SearchStrategy(base, quick))
    common = ["match", "--hands", "4", "--opponent", "always-calls", "--workers", "1",
              "--save", str(tmp_path)]
    assert "solved" not in run(*common)
    assert "river: solved 100.0%" in run(*common, "--solve")
    names = {file.stem: json.loads(file.read_text())["solve"] for file in tmp_path.iterdir()}
    assert names == {f"match-always-calls-{OURS}-seed-1": False,
                     f"match-always-calls-{OURS}-solve-seed-1": True}


def test_solving_from_the_flop(run, tmp_path, monkeypatch):
    seen = []

    def make(base, settings):
        seen.append(settings.first_street)
        return SearchStrategy(base, replace(settings, flop_rounds=1, turn_rounds=1, turn_cards=1,
                                            river_rounds=1))

    monkeypatch.setattr(shared, "SearchStrategy", make)
    output = run("match", "--hands", "4", "--opponent", "always-calls", "--workers", "1",
                 "--solve", "flop", "--save", str(tmp_path))
    assert seen == ["flop"] and "flop: solved 100.0%" in output
    file, = tmp_path.iterdir()
    assert file.stem == f"match-always-calls-{OURS}-solve-flop-seed-1"
    assert json.loads(file.read_text())["solve_from"] == "flop"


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


@pytest.fixture
def habits(monkeypatch, tmp_path):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    prior = calibrate.measure_prior(StubStrategy(), 40)
    prior.save(calibrate.prior_path(OURS))


@pytest.mark.parametrize("command", ["match", "attack", "watch"])
def test_adapting_needs_the_habits_first(run, monkeypatch, tmp_path, command):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="calibrate"):
        run(command, "--hands", "8000", "--adapt")


def test_match_with_the_adapting_bot(run, habits, tmp_path):
    options = ["match", "--adapt", "--opponent", "maniac", "--session", "20", "--seed", "5"]
    output = run(*options, "--hands", "130", "--workers", "1", "--save", str(tmp_path / "new"))
    assert "over 120 hands" in output  # whole sessions only
    assert run(*options, "--hands", "130", "--workers", "2") == output
    saved = json.loads((tmp_path / "new" / f"match-maniac-{OURS}-adapt-seed-5.json").read_text())
    rows = saved["chips_per_hand_by_session"]
    assert len(rows) == 3 and sum(rows) / 3 == pytest.approx(saved["big_blinds_per_100"])
    assert saved["adapt_settings"]["cap"] == AdaptSettings().cap
    assert saved["adapt"] and saved["session"] == 20 and saved["sources"]["preflop exact"] > 60


def test_adapting_on_solving_uses_the_stored_habits(run, habits, monkeypatch, tmp_path):
    quick = Settings(turn_rounds=1, turn_cards=1, river_rounds=1)
    monkeypatch.setattr(shared, "SearchStrategy", lambda base: SearchStrategy(base, quick))
    output = run("match", "--adapt", "--solve", "--opponent", "always-calls", "--session", "4",
                 "--hands", "16", "--workers", "1", "--save", str(tmp_path / "new"))
    assert "river: solved 100.0%" in output
    assert (tmp_path / "new" / f"match-always-calls-{OURS}-solve-adapt-seed-1.json").exists()


def test_the_adapting_match_learns_and_starts_fresh_in_each_session(run, habits, monkeypatch):
    bots = []
    fresh = cli.AdaptiveBot.fresh
    monkeypatch.setattr(cli.AdaptiveBot, "fresh",
                        lambda *args: bots.append(fresh(*args)) or bots[-1])
    run("match", "--adapt", "--opponent", "maniac", "--session", "10", "--hands", "40",
        "--workers", "1")
    assert [bot.model.hands for bot in bots] == [10] * 4


def test_watching_the_adapting_bot(run, habits):
    output = run("watch", "--adapt", "--hands", "30", "--opponent", "always-calls")
    trust = [line.split()[-1] for line in output.splitlines() if "trust in what it" in line]
    assert len(trust) == 30 and trust[-1] != "0%" and len(set(trust)) > 3
    looks = [line for line in output.splitlines() if "Opponent looks like a player who" in line]
    assert len(looks) == 30 and "who calls nearly everything" in looks[-1]
    assert "trust" not in run("watch", "--hands", "1")


def test_attacking_the_adapting_bot(run, habits, tmp_path):
    options = ["attack", "--adapt", "--session", "6", "--mislead-hands", "2",
               "--hands", "24", "--workers", "1"]
    output = run(*options, "--mislead", "folds", "--save", str(tmp_path / "new"))
    assert "false habit: folds" in output and "false habit: none" not in output
    (file,) = (tmp_path / "new").iterdir()
    assert file.name == f"attack-from-preflop-misled-folds-{OURS}-adapt-seed-1.json"
    saved = json.loads(file.read_text())
    chips = saved["attacker_chips_by_session_and_deal"]
    assert saved["misleading_deals"] == 2
    assert [len(chips[bot][0]) for bot in ("baseline", "adapting")] == [6, 6]
    assert len(chips["baseline"]) == 2
    everything = run("attack", "--adapt", "--session", "2", "--mislead-hands", "1",
                     "--hands", "8", "--workers", "1")
    assert all(f"false habit: {habit}" in everything for habit in HABITS)


@pytest.mark.parametrize("wrong", [
    ["match", "--adapt", "--hands", "1999"], ["attack", "--adapt", "--hands", "100"],
    ["attack", "--adapt", "--session", "75"], ["attack", "--adapt", "--mislead-hands", "0"],
    ["match", "--adapt", "--session", "1"], ["attack", "--mislead", "folds"]])
def test_wrong_combinations_are_refused(run, wrong):
    with pytest.raises(SystemExit):
        run(*wrong)


@pytest.mark.parametrize("command", ["match", "attack"])
def test_a_bad_save_folder_is_noticed_before_playing(run, tmp_path, command):
    (tmp_path / "file").write_text("in the way")
    with pytest.raises(SystemExit, match="Cannot save"):
        run(command, "--save", str(tmp_path / "file" / "results"))
    assert not folders


def test_checking_a_place_to_save(tmp_path):
    shared.check_file(tmp_path / "new" / "result.json")
    assert (tmp_path / "new").is_dir() and not list((tmp_path / "new").iterdir())
    with pytest.raises(SystemExit, match="is a folder"):
        shared.check_file(tmp_path / "new")


def test_download_command(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path / "chosen"))
    monkeypatch.setattr(baseline, "fetch_source", lambda data: calls.append(("code", data)))
    monkeypatch.setattr(baseline, "prepare", lambda data, workers: calls.append(("all", data)))
    for extra in (["--code-only"], []):
        monkeypatch.setattr(sys, "argv", ["baseline", *extra])
        baseline.main()
    assert calls == [("code", tmp_path / "chosen"), ("all", tmp_path / "chosen")]


@pytest.mark.parametrize("trained", [True, False])
@pytest.mark.parametrize("command", ["match", "attack", "watch"])
def test_the_adapting_bot_uses_the_settings_of_its_strategy(
        run, habits, monkeypatch, tmp_path, command, trained):
    if trained:  # the stub then counts as a strategy we trained ourselves
        monkeypatch.setattr(calibrate, "TrainedStrategy", StubStrategy)
        monkeypatch.setattr(StubStrategy, "folder", "ours", raising=False)
    used = []
    fresh = cli.AdaptiveBot.fresh
    monkeypatch.setattr(cli.AdaptiveBot, "fresh",
                        lambda *args: used.append(fresh(*args)) or used[-1])
    extra = {"match": ["--session", "2", "--hands", "8", "--opponent", "maniac"],
             "attack": ["--session", "2", "--hands", "8", "--mislead-hands", "1",
                        "--mislead", "folds"], "watch": ["--hands", "1"]}[command]
    if command != "watch":
        extra += ["--workers", "1", "--save", str(tmp_path / "new")]
    run(command, "--adapt", *extra)
    expected = AdaptSettings()
    assert {bot.settings for bot in used} == {expected}
    if command != "watch":
        file, = (tmp_path / "new").iterdir()
        assert json.loads(file.read_text())["adapt_settings"] == asdict(expected)


def test_shorter_stacks(run, tmp_path):
    common = ["--hands", "8", "--workers", "1", "--stack", "7", "--save", str(tmp_path)]
    run("match", "--opponent", "always-all-in", *common)
    run("attack", *common)
    for name in ("match-always-all-in", "attack-from-preflop"):
        saved = json.loads((tmp_path / f"{name}-7-blinds-{OURS}-seed-1.json").read_text())
        assert saved["stack"] == 7
        assert max(map(abs, saved["chips_per_hand_by_pair"])) <= 700
    strategy = AnyStack(StubStrategy())
    assert saved["chips_per_hand_by_pair"] == measure(Attacker(strategy), 8, stack=700)[1]
    assert saved["chips_per_hand_by_pair"] != measure(Attacker(strategy), 8)[1]


@pytest.mark.parametrize("first", ["turn", "flop"])
def test_solving_with_shorter_stacks(run, monkeypatch, first):
    quick = Settings(first, flop_rounds=1, turn_rounds=1, turn_cards=1, river_rounds=1)
    monkeypatch.setattr(shared, "SearchStrategy", lambda base, _=None: SearchStrategy(base, quick))
    output = run("match", "--opponent", "always-calls", "--hands", "8", "--workers", "1",
                 "--stack", "30", "--solve", first)
    assert f"{first}: solved 100.0%" in output and "river: solved 100.0%" in output


@pytest.mark.parametrize("options", [["--stack", "0"], ["--stack", "101"],
                                     ["--stack", "50", "--adapt"]])
def test_stacks_that_cannot_be_measured_are_refused(run, options):
    for command in ("match", "attack"):
        with pytest.raises(SystemExit):
            run(command, *options)

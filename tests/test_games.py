import json
import sys
from dataclasses import asdict

import pytest

from conftest import StubStrategy
from pokerbot import calibrate, cli, games
from pokerbot.adaptive import AdaptSettings
from pokerbot.games import Game, depths, play_game, play_session, summarize
from pokerbot.opponents import AllInBot, GtoBot, StyleBot
from pokerbot.search import SearchStrategy, Settings
from pokerbot.table import CHECK, FOLD, STACK
from test_opponent_model import make_prior


class Folder:
    def new_hand(self):
        pass

    def act(self, view, rng):
        return FOLD if view.to_call else CHECK


def test_a_game_ends_when_one_player_has_all_the_chips():
    for number in range(20):
        game = play_game(AllInBot(), AllInBot(), (3000, 5000), str(number))
        assert game.share in (0, 1) and game.stacks[0] == 3000
        assert max(game.stacks) <= 4000  # the smaller of two stacks that add up to 8000


def test_folding_every_hand_loses_the_game():
    game = play_game(Folder(), AllInBot(), (1000, 1000), "x")
    # It loses the blinds in turn, until they take its last chips and it needs luck.
    assert len(game.stacks) >= 13 and game.stacks[1] in (950, 900)


def test_the_chance_of_winning_is_the_share_of_the_chips():
    played = [[play_game(AllInBot(), AllInBot(), (1000, 3000), str(i))] for i in range(600)]
    found = summarize(played)
    assert found["won"] == pytest.approx(0.25, abs=0.06) and found["games"] == 600


def test_the_button_moves_after_every_hand():
    buttons, firsts = [], set()

    class Noting(StyleBot):
        def act(self, view, rng):
            if view.street == "preflop" and not view.history:
                buttons.append(view.button)
            return super().act(view, rng)

    for number in range(12):
        buttons.clear()
        player = Noting(call_above=-1, raise_above=2, bluff=0, size=0)
        play_game(player, player, (2000, 2000), str(number))
        # Hands with a stack below the small blind have no decision, and those come last.
        assert len(buttons) > 3
        assert all(a != b for a, b in zip(buttons, buttons[1:]))
        firsts.add(buttons[0])
    assert firsts == {0, 1}


def test_a_game_that_never_ends_is_stopped(monkeypatch):
    monkeypatch.setattr(games, "MOST_HANDS", 7)
    caller = StyleBot(call_above=-1, raise_above=2, bluff=0, size=0)
    game = play_game(caller, caller, (STACK, STACK), "x")
    assert len(game.stacks) == 7 and 0 < game.share < 1


def test_the_same_name_gives_the_same_game():
    bot = GtoBot(StubStrategy())
    assert play_game(bot, AllInBot(), (500, 700), "a") == play_game(bot, AllInBot(), (500, 700), "a")


def test_one_bot_plays_a_whole_session():
    made, seen = [], []

    class Learner(AllInBot):
        def hand_over(self, record):
            seen.append(record.stack)

    def make():
        made.append(1)
        return Learner()

    played = play_session(make, AllInBot, (400, 400), 5, 1, 0)
    assert len(made) == 1 and len(played) == 5
    assert seen == [stack for game in played for stack in game.stacks]


def test_the_summary_treats_a_session_as_one_sample():
    won, lost = Game(1, (100,)), Game(0, (100, 200, 300))
    found = summarize([[won, won], [won, lost], [lost, lost], [won, lost]])
    assert (found["won"], found["games"]) == (0.5, 8)
    assert found["margin_95"] == pytest.approx(1.96 * (0.5 / 3) ** 0.5 / 2)
    assert (found["median_hands"], found["longest"]) == (3, 3)


def test_depths_add_up():
    found = depths([[Game(1, (500, 501, 10_000)), Game(0, (30,))]])
    assert found[5] == 0.5 and found[10] == 0.25 and found[100] == 0.25
    assert sum(found.values()) == 1


@pytest.fixture
def run(monkeypatch, tmp_path, capsys):
    # Without this, the real strategy would be played where it has been downloaded.
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(cli, "TrainedStrategy", lambda folder: StubStrategy())
    monkeypatch.setattr(cli.download, "is_ready", lambda: True)
    monkeypatch.setattr(games, "load_prior", lambda strategy, path: make_prior())
    monkeypatch.setattr(games, "warm_up", lambda: None)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["games", *args, "--workers", "1"])
        games.main()
        return capsys.readouterr().out

    return run


@pytest.mark.parametrize("options", [[], ["--adapt", "--games", "2"]])
def test_the_command(run, tmp_path, options):
    file = tmp_path / "games.json"
    output = run("--opponent", "maniac", "--stacks", "5", "15", "--sessions", "3", *options,
                 "--save", str(file))
    assert "would win 25%" in output and "maniac" in output
    saved = json.loads(file.read_text())
    assert saved["stacks"] == [5, 15] and saved["adapt"] == bool(options)
    shares = saved["opponents"]["maniac"]["share_by_game"]
    assert len(shares) == 3 and len(shares[0]) == (2 if options else 1)


def test_whole_games_can_be_played_with_solving(run, monkeypatch, tmp_path):
    quick = Settings(turn_rounds=1, turn_cards=1, river_rounds=1)
    made = []
    monkeypatch.setattr(cli, "SearchStrategy",
                        lambda base: made.append(SearchStrategy(base, quick)) or made[0])
    labels = []
    monkeypatch.setattr(games, "load_prior",
                        lambda strategy, label: labels.append(label) or make_prior())
    file = tmp_path / "games.json"
    run("--opponent", "always-calls", "--stacks", "60", "40", "--sessions", "2", "--solve",
        "--adapt", "--save", str(file))
    assert json.loads(file.read_text())["solve"] and made[0]._solutions._items
    assert labels == [f"trained-{cli.download.NAME}"]  # the habits of the stored strategy


@pytest.mark.parametrize("options", [["--stacks", "101", "100"], ["--stacks", "0", "5"],
                                     ["--sessions", "1"], ["--games", "0"]])
def test_senseless_options_are_refused(run, options):
    with pytest.raises(SystemExit):
        run(*options)


@pytest.mark.parametrize("trained", [True, False])
def test_the_adapting_bot_uses_the_settings_of_its_strategy(run, monkeypatch, tmp_path, trained):
    if trained:  # the stub then counts as a strategy we trained ourselves
        monkeypatch.setattr(cli, "TrainedStrategy", lambda folder: StubStrategy())
        monkeypatch.setattr(calibrate, "TrainedStrategy", StubStrategy)
    used = []
    fresh = games.AdaptiveBot.fresh
    monkeypatch.setattr(games.AdaptiveBot, "fresh",
                        lambda *args: used.append(fresh(*args)) or used[-1])
    file = tmp_path / "games.json"
    run("--adapt", "--opponent", "maniac", "--stacks", "5", "5", "--sessions", "2",
        "--save", str(file), *(["--trained", "ours"] if trained else []))
    expected = AdaptSettings()
    assert {bot.settings for bot in used} == {expected}
    assert json.loads(file.read_text())["adapt_settings"] == asdict(expected)

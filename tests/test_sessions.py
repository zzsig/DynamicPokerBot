import json
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from random import Random

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot import calibrate, cli, sessions
from pokerbot.adaptive import AdaptiveBot, AdaptSettings
from pokerbot.opponent_model import LearningSettings, OpponentModel, Prior
from pokerbot.opponents import OPPONENTS, GtoBot
from pokerbot.practice import (
    CONFIRM, HELD_OUT, OPENINGS, PRACTICE, RETUNED, SOLVED, TUNING, LeakyBot, SwitchingBot)
from pokerbot.search import SearchStrategy
from pokerbot.search import Settings as SearchSettings
from pokerbot.sessions import (
    Setup, average_gain, by_progress, changed_settings, compare, opponent_groups, play_session, report, summary,
    t_quantile)
from pokerbot.stacks import AnyStack
from pokerbot.table import CALL, CHECK, FOLD, STACK, STREETS, Action, Hand
from pokerbot.trained import TrainedStrategy
from test_opponent_model import make_prior


EVERYONE = list(sessions.PLAYERS)


class Folder:
    """Folds, and notes the cards it was dealt and what it was told."""

    made = []

    def __init__(self):
        self.holes, self.records = [], []
        Folder.made.append(self)

    def new_hand(self):
        self.holes.append(None)

    def act(self, view, rng):
        self.holes[-1] = view.hole
        return FOLD if view.to_call else CHECK

    def hand_over(self, record):
        self.records.append(record)


@pytest.fixture
def setup(stub_strategy):
    return Setup(stub_strategy, make_prior(), hands=12, seed=3,
                 candidate=changed_settings(["cap=0.5"]))


# Practice opponents


def test_leaky_bot_moves_the_planted_share(stub_strategy):
    hand = Hand.deal(Random(1), 0)
    hand.act(Action("raise", 300))
    base = stub_strategy.decide(hand.view())
    leaky = LeakyBot(stub_strategy, "passive", "fold", 0.5).decide(hand.view())
    assert leaky.probability(CALL) == pytest.approx(base.probability(CALL) / 2)
    assert leaky.probability(FOLD) == pytest.approx(
        base.probability(FOLD) + base.probability(CALL) / 2)
    assert sum(leaky.probabilities) == pytest.approx(1)


def test_leaky_bot_keeps_to_its_streets_and_never_folds_for_free(stub_strategy):
    hand = Hand.deal(Random(1), 0)
    river_only = LeakyBot(stub_strategy, "passive", "fold", 1.0, ("river",))
    assert river_only.decide(hand.view()) == stub_strategy.decide(hand.view())
    hand.act(CALL)
    always = LeakyBot(stub_strategy, "passive", "fold", 1.0)
    assert always.decide(hand.view()) == stub_strategy.decide(hand.view())


def test_switching_bot_changes_after_its_hand():
    bot = SwitchingBot(OPPONENTS["always-calls"](), OPPONENTS["always-all-in"](), after=2)
    kinds = []
    for _ in range(4):
        bot.new_hand()
        kinds.append(bot.act(Hand.deal(Random(1), 0).view(), Random(1)).kind)
    assert kinds == ["call", "call", "raise", "raise"]


@pytest.mark.parametrize("name", PRACTICE)
def test_practice_opponents_finish_hands(name, stub_strategy):
    play_session(lambda: GtoBot(stub_strategy), lambda: PRACTICE[name](stub_strategy, 12),
                 12, 1, 0)


def test_every_set_of_opponents_is_separate():
    assert len(PRACTICE) == len(TUNING) + len(HELD_OUT) + len(CONFIRM) + len(OPENINGS) + len(
        SOLVED) + len(RETUNED)


@pytest.mark.parametrize("name, kind, streets", [
    ("leaky-raises-calls", "raise", STREETS), ("leaky-raises-folds", "raise", STREETS),
    ("leaky-raises-late", "raise", ("turn", "river")), ("leaky-calls-a-little", "passive", STREETS),
    ("leaky-folds-a-little", "fold", STREETS),
    ("leaky-slows-down", "passive", ("flop", "turn", "river")),
    ("leaky-folds-first", "fold", ("preflop",)), ("leaky-reraises-first", "raise", ("preflop",)),
    ("leaky-calls-first", "passive", ("preflop",)), ("leaky-folds-flop", "fold", ("flop",)),
    ("leaky-raises-flop", "raise", ("flop",)), ("leaky-calls-late", "passive", ("turn", "river"))])
def test_new_leaky_opponents_have_the_leak_they_are_named_for(name, kind, streets, stub_strategy):
    leaky = PRACTICE[name](stub_strategy, 100)
    extra = {street: [] for street in STREETS}
    rng = Random(4)
    for number in range(150):
        hand = Hand.deal(rng, number % 2)
        while not hand.finished:
            base, changed = stub_strategy.decide(hand.view()), leaky.decide(hand.view())
            kinds = ["passive" if a.kind in ("check", "call") else a.kind for a in base.actions]
            extra[hand.street].append(sum(
                new - old for k, new, old in zip(kinds, changed.probabilities, base.probabilities)
                if k == kind))
            hand.act(rng.choice([a for a in base.actions if a.kind != "fold"]))
    for street, changes in extra.items():
        assert min(changes) >= -1e-9
        assert (max(changes) > 0.02) == (street in streets)


def test_new_leaky_switcher_starts_calling_and_ends_raising(stub_strategy):
    bot = CONFIRM["leaky-switches"](stub_strategy, 100)
    assert (bot.first.target, bot.second.target, bot.after) == ("passive", "raise", 50)
    assert bot.first.share > 0 and bot.second.share > 0


def test_each_set_plays_its_own_opponents():
    assert sessions.opponents_in("tuning") == list(TUNING)
    assert sessions.opponents_in("held-out") == [*HELD_OUT, "itself"]
    assert sessions.opponents_in("confirm") == [*CONFIRM, "itself"]
    assert sessions.opponents_in("openings") == [*OPENINGS, "itself"]
    assert sessions.opponents_in("retuned") == [*RETUNED, "itself"]
    assert sessions.opponents_in("all") == list(PRACTICE)


# Sessions


def test_each_side_of_a_deal_has_its_own_player_and_opponent():
    Folder.made = []
    play_session(Folder, OPPONENTS["always-all-in"], 10, 1, 0)
    first, second = Folder.made
    assert len(first.records) == len(second.records) == 10
    for number in range(10):
        a, b = first.records[number], second.records[number]
        assert not set(a.hole) & set(b.hole) and a.button != b.button
        # Each only ever sees its own side: the other's cards stay hidden, as everyone folds.
        assert a.shown is None and b.shown is None


def test_every_session_starts_fresh_with_new_cards(setup):
    one = setup.session("adapting", "maniac", 0)
    setup.session("adapting", "maniac", 1)
    assert (one == setup.session("adapting", "maniac", 0)).all()
    assert (one != setup.session("adapting", "maniac", 1)).any()


def test_all_players_get_the_same_cards(monkeypatch, setup):
    seen = []

    class Seen(Folder):
        def hand_over(self, record):
            seen.append(record.hole)

    for player in ("baseline", "adapting"):
        monkeypatch.setitem(sessions.PLAYERS, player, lambda setup: Seen())
    setup.session("baseline", "maniac", 0)
    setup.session("adapting", "folds-too-much", 0)
    assert seen[:24] == seen[24:]


def test_same_result_with_any_number_of_workers(setup):
    setup.train_average_model()
    args = (["maniac", "itself"], EVERYONE, 2)
    one = compare(setup, *args, 1)
    two = compare(setup, *args, 2)
    for opponent, played in one.items():
        assert set(played) == set(EVERYONE)
        for player, winnings in played.items():
            assert winnings.shape == (2, 12)
            assert (winnings == two[opponent][player]).all()


def test_the_average_model_learns_from_every_tuning_opponent(monkeypatch, setup):
    met = []
    for name in TUNING:
        real = TUNING[name]
        monkeypatch.setitem(PRACTICE, name,
                            lambda s, n, name=name, real=real: met.append(name) or real(s, n))
    setup.train_average_model()
    assert set(met) == set(TUNING) - {"itself"}
    fixed, adapting = (sessions.PLAYERS[name](setup) for name in ("average-model", "adapting"))
    assert not fixed.learning and fixed.model.hands == 12 and fixed.model is not setup.average
    assert adapting.learning and adapting.model.hands == 0


def test_rotation_deals_one_hand_to_each_in_turn():
    turns = []

    class Turn(Folder):
        def new_hand(self):
            turns.append(self)

    first, second = Turn(), Turn()
    rotation = sessions._Rotation([first, second])
    for _ in range(4):
        rotation.new_hand()
    assert turns == [first, second, first, second]


def test_the_bot_and_the_opponent_draw_separate_random_numbers():
    draws = {"bot": [], "opponent": []}

    class Draws(Folder):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def act(self, view, rng):
            draws[self.name].append(rng.random())
            return view.passive

    play_session(lambda: Draws("bot"), lambda: Draws("opponent"), 5, 1, 0)
    assert len(set(draws["bot"] + draws["opponent"])) == len(draws["bot"]) * 2


def test_the_opponents_luck_does_not_depend_on_the_bot():
    def draws(extra):
        seen = []

        class Greedy(Folder):
            def act(self, view, rng):
                for _ in range(extra):
                    rng.random()
                return view.passive

        class Watching(Folder):
            def act(self, view, rng):
                seen.append(rng.random())
                return view.passive

        play_session(Greedy, Watching, 5, 1, 0)
        return seen

    assert draws(0) == draws(3)


def test_range_is_worked_out_over_sessions():
    # Two sessions that disagree completely, however many hands each has.
    winnings = np.array([[100.0] * 500, [-100.0] * 500])
    result = summary(winnings)
    assert result.rate == 0 and result.hands == 2000
    assert result.margin == pytest.approx(12.706 * 100)
    parts = by_progress(np.tile([0.0] * 6 + [100.0] * 6, (3, 1)), 2)
    assert [part.rate for part in parts] == [0, 100]


@pytest.mark.parametrize("degrees, value", [
    (1, 12.706), (4, 2.776), (5, 2.571), (10, 2.228), (23, 2.069), (100, 1.984)])
def test_t_quantile_matches_the_tables(degrees, value):
    assert t_quantile(degrees) == pytest.approx(value, abs=0.01)


def test_average_gain_weighs_opponents_equally():
    zero = np.zeros((3, 4))
    results = {"maniac": {"adapting": zero + 100, "baseline": zero},
               "solid": {"adapting": zero - 50, "baseline": zero},
               "random": {"adapting": zero + 550, "baseline": zero},
               "itself": {"adapting": zero - 999, "baseline": zero}}
    assert average_gain(results, "adapting", "baseline", ["maniac", "solid"]).rate == 25
    text = report(results)
    assert "average of 3 opponents: all\n  adapting over baseline:   +200.0" in text
    assert "average of 2 opponents: with rules of their own, without the easiest" in text


def test_groups_keep_leaky_and_scripted_opponents_apart():
    groups = opponent_groups([*HELD_OUT, "itself"])
    assert groups["near the baseline, with one leak"] == [
        "leaky-calls", "leaky-gives-up", "leaky-aggressive"]
    assert "itself" not in groups["all"] and len(groups["all"]) == len(HELD_OUT)
    assert not {"random", "always-calls", "leaky-calls"} & set(
        groups["with rules of their own, without the easiest"])


def test_report_names_every_comparison(setup):
    setup.train_average_model()
    text = report(compare(setup, ["maniac"], EVERYONE, 2, 1))
    for line in ("adapting over baseline", "adapting over average-model",
                 "candidate over baseline", "candidate over adapting",
                 "average-model over baseline", "second half", "quarter"):
        assert line in text
    assert "over baseline" not in report(compare(setup, ["maniac"], ["baseline"], 2, 1))


def test_saved_results_give_the_same_report(setup, tmp_path):
    results = compare(setup, ["maniac", "traps"], ["baseline", "adapting"], 3, 1)
    sessions.save(tmp_path / "saved.json", setup, results, gaps="nearest")
    saved = json.loads((tmp_path / "saved.json").read_text())
    assert saved["strategy_sha256"] == {"meta.json": "stub"} and "commit" in saved
    assert (saved["seed"], saved["hands"], saved["gaps"]) == (3, 12, "nearest")
    assert report(sessions.load(tmp_path / "saved.json")) == report(results)


# Calibration


def test_measured_habits_match_the_strategy(stub_strategy):
    prior = calibrate.measure_prior(stub_strategy, 400, workers=2)
    # The stub raises half its strong hands and a tenth of its weak ones, whatever happens.
    opening = prior.rates("preflop blind")
    assert 0.1 < opening[2] < 0.5 and opening.sum() == pytest.approx(1)
    assert prior.rates("preflop free")[0] == 0
    assert prior.style.max() == 0 and prior.bluff < 0.9


def test_both_seats_are_recorded(stub_strategy):
    first, second = calibrate.self_play(stub_strategy, 1, 0)
    assert (first.seat, second.seat) == (0, 1) and first.history == second.history
    assert (first.shown is None) == (second.shown is None)
    assert first.shown in (None, second.hole)


def test_a_changed_baseline_needs_new_habits(tmp_path, stub_strategy, monkeypatch):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    for gaps in ("nearest", "uniform"):  # the message must name the options in use
        stub_strategy.gaps = gaps
        with pytest.raises(FileNotFoundError, match=f"calibrate --gaps {gaps}"):
            calibrate.load_prior(stub_strategy)
    prior = make_prior()
    prior.fingerprint = calibrate.fingerprint(stub_strategy)
    prior.save(calibrate.prior_path())
    assert isinstance(calibrate.load_prior(stub_strategy), Prior)
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(ValueError, match="changed.*--gaps nearest --workers 1"):
        calibrate.load_prior(StubStrategy(weak=(0.1, 0.8, 0.1)))


def test_each_strategy_has_its_own_habits(tmp_path, stub_strategy, monkeypatch):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    prior = make_prior()
    prior.fingerprint = calibrate.fingerprint(stub_strategy)
    prior.save(calibrate.prior_path("trained-ours"))
    assert isinstance(calibrate.load_prior(stub_strategy, "trained-ours"), Prior)
    with pytest.raises(FileNotFoundError):
        calibrate.load_prior(stub_strategy)


def test_habits_can_come_with_a_strategy(tmp_path, stub_strategy, monkeypatch):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path / "data"))
    (tmp_path / "data").mkdir()

    class Ours(TrainedStrategy):
        def __init__(self):
            self.folder = tmp_path
        decide = stub_strategy.decide

    with pytest.raises(FileNotFoundError, match="--trained"):
        calibrate.load_prior(Ours(), "trained-ours")
    shipped = make_prior()
    shipped.fingerprint = "of an earlier version"
    shipped.save(tmp_path / calibrate.SHIPPED_HABITS)
    with pytest.raises(ValueError, match="changed"):  # they are checked like any others
        calibrate.load_prior(AnyStack(Ours()), "trained-ours")
    shipped.fingerprint = calibrate.fingerprint(stub_strategy)
    shipped.save(tmp_path / calibrate.SHIPPED_HABITS)
    assert calibrate.load_prior(Ours(), "trained-ours").rates("flop free") is not None
    # Habits measured on this computer go first.
    shipped.fingerprint = "of an earlier version"
    shipped.save(calibrate.prior_path("trained-ours"))
    with pytest.raises(ValueError, match="changed"):
        calibrate.load_prior(Ours(), "trained-ours")


def test_a_solving_bot_starts_from_the_habits_of_its_stored_strategy(
        tmp_path, stub_strategy, monkeypatch):
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    prior = make_prior()
    prior.fingerprint = calibrate.fingerprint(stub_strategy)
    prior.save(calibrate.prior_path())
    solving = SearchStrategy(stub_strategy)
    monkeypatch.setattr(solving, "decide", None)  # nothing may be solved just to load them
    assert isinstance(calibrate.load_prior(AnyStack(solving)), Prior)
    assert calibrate.stored(AnyStack(solving)) is calibrate.stored(solving) is solving.base
    assert isinstance(calibrate.load_prior(solving), Prior)
    assert calibrate.stored(solving) is calibrate.stored(stub_strategy) is stub_strategy


# Settings and strategies to compare


def test_tightens_up_switches_from_calling_to_folding_half_way(stub_strategy):
    bot = RETUNED["leaky-tightens-up"](stub_strategy, 10)
    leaks = []
    for _ in range(10):
        bot.new_hand()
        leaks.append((bot.current.source, bot.current.target))
    assert leaks == [("fold", "passive")] * 5 + [("passive", "fold")] * 5


def test_the_average_model_is_trained_without_solving(stub_strategy, monkeypatch):
    solving = SearchStrategy(stub_strategy)
    monkeypatch.setattr(solving, "decide", None)
    setup = Setup(solving, make_prior(), hands=6)
    setup.train_average_model()
    assert setup.average.hands == 6


def test_candidate_settings():
    adapt, learning = changed_settings(["cap=0.6", "trust_needed=5"])
    assert adapt == AdaptSettings(cap=0.6)
    assert learning == LearningSettings(trust_needed=5.0)
    assert changed_settings([]) == (AdaptSettings(), LearningSettings())


@pytest.mark.parametrize("change, message", [
    ("cup=1", "unknown settings: cup"), ("cap=much", "much"), ("cap", "convert"),
    ("cap=1.5", "0 to 1"), ("cap=nan", "0 to 1"),
    ("cap=-0.1", "0 to 1")])
def test_bad_candidate_settings(change, message):
    with pytest.raises(ValueError, match=message):
        changed_settings([change])


def test_changes_start_from_the_settings_given():
    adapt, _ = changed_settings(["worthwhile=100"], AdaptSettings(cap=0.5))
    assert adapt == AdaptSettings(cap=0.5, worthwhile=100)


def test_the_candidate_differs_only_in_its_settings(setup):
    setup = replace(setup, candidate=changed_settings(["cap=0.5", "trust_needed=6"]))
    candidate = sessions.PLAYERS["candidate"](setup)
    assert candidate.model.settings == LearningSettings(trust_needed=6)
    assert candidate.settings == AdaptSettings(cap=0.5)
    assert candidate.strategy is setup.strategy and candidate.model.hands == 0
    assert sessions.PLAYERS["adapting"](setup).settings == AdaptSettings()


def test_opponents_play_the_stored_strategy_or_the_one_given(stub_strategy):
    solving, other = SearchStrategy(stub_strategy), StubStrategy()
    own = Setup(solving, make_prior())
    assert own._opponent("itself")().strategy is stub_strategy
    assert sessions.PLAYERS["adapting"](own).strategy is solving
    fixed = Setup(solving, make_prior(), opponent_strategy=other)
    assert fixed._opponent("leaky-folds")().strategy is other


def test_a_solving_bot_adapts_over_a_whole_session(stub_strategy):
    quick = SearchStrategy(stub_strategy, SearchSettings(turn_rounds=1, turn_cards=1,
                                                         river_rounds=1))
    bots = []
    prior = calibrate.measure_prior(stub_strategy, 40)

    def make():
        bots.append(AdaptiveBot.fresh(quick, prior))
        return bots[-1]

    play_session(make, OPPONENTS["always-calls"], 10, 1, 0)
    assert all(bot.sources["river", "solved"] for bot in bots)
    assert all(bot.model.hands == 10 and bot.model.trust > 0 for bot in bots)


# Command lines


def test_commands(monkeypatch, capsys, tmp_path):
    made = []

    def make(gaps):
        made.append(gaps)
        return StubStrategy(gaps=gaps)

    monkeypatch.setattr(cli, "GtoStrategy", make)
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))

    def run(module, *args):
        monkeypatch.setattr(sys, "argv", ["pokerbot", *args])
        module.main()
        return capsys.readouterr().out

    assert "Saved" in run(calibrate, "--hands", "40", "--workers", "1", "--gaps", "uniform")
    saved = tmp_path / "out" / "result.json"
    output = run(sessions, "--opponent", "maniac", "--sessions", "2", "--hands", "8",
                 "--workers", "1", "--gaps", "uniform", "--save", str(saved))
    assert "maniac" in output and "adapting over average-model" in output
    kept = json.loads(saved.read_text())["chips_per_hand_by_session_and_quarter"]
    assert np.array(kept["maniac"]["adapting"]).shape == (2, 4)
    assert made == ["uniform"] * 2
    assert run(sessions, "--report", str(saved)) == output
    with pytest.raises(SystemExit, match="is a folder"):  # noticed before anything is played
        run(sessions, "--opponent", "maniac", "--save", str(tmp_path))
    assert made == ["uniform"] * 2
    with pytest.raises(FileNotFoundError):  # the default play has habits of its own
        run(sessions, "--opponent", "maniac")
    with pytest.raises(SystemExit):
        run(sessions, "--sessions", "1")


@pytest.fixture
def command(monkeypatch, capsys, tmp_path):
    made = []

    def make(kind):
        return lambda *args, **options: made.append((kind, *args)) or StubStrategy()

    monkeypatch.setattr(cli, "GtoStrategy", make("own"))
    monkeypatch.setattr(cli, "TrainedStrategy", make("trained"))
    monkeypatch.setattr(sessions, "GtoStrategy", make("published for opponents"))
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path / "data"))
    (tmp_path / "data").mkdir()

    def run(module, *args):
        monkeypatch.setattr(sys, "argv", ["pokerbot", *args])
        module.main()
        return capsys.readouterr().out

    run.made = made
    return run


PUBLISHED = ["--gaps", "nearest"]  # named, so that these tests don't depend on the default
SHORT = ["--opponent", "leaky-folds", "--sessions", "2", "--hands", "4", "--workers", "1"]


def test_adapting_on_a_trained_strategy(command, tmp_path):
    folder, saved = tmp_path / "ours", tmp_path / "result.json"
    command(calibrate, "--trained", str(folder), "--hands", "40", "--workers", "1")
    assert calibrate.prior_path("trained-ours").exists()
    command.made.clear()
    output = command(sessions, *SHORT, "--trained", str(folder), "--players", "adapting",
                     "--try", "cap=0.6", "--opponents-from", "published", "--save", str(saved))
    assert command.made == [("trained", folder), ("published for opponents",)]
    assert "candidate over adapting" in output and "average-model" not in output
    kept = json.loads(saved.read_text())
    assert kept["trained"] == str(folder) and not kept["solve"]
    assert kept["opponents_from"] == "published" and kept["candidate"][0]["cap"] == 0.6
    command.made.clear()
    command(sessions, *SHORT, "--trained", str(folder), "--players", "baseline")
    assert command.made == [("trained", folder)]


def test_strong_opponents_can_play_another_trained_strategy(command, monkeypatch, tmp_path):
    ours, other, saved = tmp_path / "ours", tmp_path / "other", tmp_path / "result.json"
    command(calibrate, "--trained", str(ours), "--hands", "40", "--workers", "1")
    command.made.clear()
    met, compare = [], sessions.compare
    monkeypatch.setattr(sessions, "compare", lambda setup, *args: met.append(
        (setup.strategy, setup.opponent_strategy)) or compare(setup, *args))
    command(sessions, *SHORT, "--trained", str(ours), "--players", "adapting",
            "--opponents-from", str(other), "--save", str(saved))
    assert command.made == [("trained", ours), ("trained", other)]
    (bots, theirs), = met
    assert isinstance(theirs, StubStrategy) and theirs is not calibrate.stored(bots)
    assert json.loads(saved.read_text())["opponents_from"] == str(other)


@pytest.mark.parametrize("args, message", [
    (["--players", "candidate"], "needs --try"), (["--try", "cup=1"], "unknown settings"),
    (["--trained", "ours", "--gaps", "uniform"], "not allowed with")])
def test_bad_options_are_refused_before_loading(command, capsys, args, message):
    with pytest.raises(SystemExit):
        command(sessions, *SHORT, *args)
    assert message in capsys.readouterr().err and not command.made


def test_the_candidate_only_plays_when_asked(command):
    command(calibrate, *PUBLISHED, "--hands", "40", "--workers", "1")
    assert "candidate" not in command(sessions, *SHORT, *PUBLISHED)


def test_calibrating_cannot_solve(command, capsys):
    with pytest.raises(SystemExit):
        command(calibrate, "--solve")


def test_learning_first_is_not_counted_and_carries_over(stub_strategy, monkeypatch):
    bots, opponents = [], []
    fresh, real = sessions.PLAYERS["adapting"], PRACTICE["maniac"]
    monkeypatch.setitem(sessions.PLAYERS, "adapting",
                        lambda s: bots.append(fresh(s)) or bots[-1])
    lengths = []

    class Counting:
        def __init__(self, bot):
            self.bot, self.hands = bot, 0
            opponents.append(self)

        def new_hand(self):
            self.hands += 1

        def act(self, view, rng):
            return self.bot.act(view, rng)

    monkeypatch.setitem(PRACTICE, "maniac",
                        lambda s, n: lengths.append(n) or Counting(real(s, n)))
    setup = Setup(stub_strategy, make_prior(), hands=5, seed=3, learn_first=8)
    assert len(setup.session("adapting", "maniac", 0)) == 5
    assert [bot.model.hands for bot in bots] == [13, 13]
    setup.session("baseline", "maniac", 0)  # its opponent plays the first deals as well
    assert [opponent.hands for opponent in opponents] == [13] * 4 and lengths == [13] * 4


def test_only_the_deals_that_count_have_another_stack(stub_strategy, monkeypatch):
    stacks = []

    class Watched(GtoBot):
        def act(self, view, rng):
            stacks.append(view.stack)
            return super().act(view, rng)

    monkeypatch.setitem(PRACTICE, "maniac", lambda s, n: Watched(s))
    replace(Setup(stub_strategy, make_prior(), hands=5), stack=2500).session("adapting", "maniac", 0)
    assert set(stacks) == {2500}
    stacks.clear()
    setup = Setup(stub_strategy, make_prior(), hands=0, learn_first=8, stack=2500)
    setup.session("adapting", "maniac", 0)
    assert set(stacks) == {STACK}


def test_stack_option(command, tmp_path, capsys):
    command(calibrate, *PUBLISHED, "--hands", "40", "--workers", "1")
    saved = tmp_path / "result.json"
    command(sessions, *SHORT, *PUBLISHED, "--players", "baseline", "--stack", "25",
            "--save", str(saved))
    details = json.loads(saved.read_text())
    assert details["stack"] == 2500
    older = tmp_path / "older.json"  # from before there was a choice
    del details["stack"]
    older.write_text(json.dumps(details | {"commit": "older"}))
    with pytest.raises(ValueError, match="same cards.*: stack"):
        sessions.load_together([saved, older])
    for stack in ("0", "101"):
        with pytest.raises(SystemExit):
            command(sessions, *SHORT, "--stack", stack)
        assert "--stack must be from 1 to 100" in capsys.readouterr().err


def test_learning_first_never_solves(stub_strategy, monkeypatch):
    solving = SearchStrategy(stub_strategy)
    monkeypatch.setattr(solving, "decide", None)
    setup = Setup(solving, make_prior(), hands=0, learn_first=4)
    assert len(setup.session("adapting", "always-calls", 0)) == 0


def test_players_saved_apart_are_reported_together(setup, tmp_path):
    def run(name, players, **changes):
        used = replace(setup, **changes)
        sessions.save(tmp_path / name, used, compare(used, ["maniac", "traps"], players, 2, 1))
        return tmp_path / name

    first, second = run("first", ["adapting"]), run("second", ["candidate"])
    together = run("together", ["adapting", "candidate"])
    assert report(sessions.load_together([first, second])) == report(sessions.load(together))
    with pytest.raises(ValueError, match="repeats the player adapting"):
        sessions.load_together([first, together])
    with pytest.raises(ValueError, match="same cards.*: seed"):
        sessions.load_together([first, run("other", ["candidate"], seed=4)])
    results = sessions.compare(setup, ["maniac"], ["candidate"], 2, 1)
    sessions.save(tmp_path / "fewer", setup, results)
    with pytest.raises(ValueError, match="same cards.*: opponents"):
        sessions.load_together([first, tmp_path / "fewer"])
    sessions.save(tmp_path / "longer", setup,
                  compare(setup, ["maniac", "traps"], ["candidate"], 3, 1))
    with pytest.raises(ValueError, match="number of sessions"):
        sessions.load_together([first, tmp_path / "longer"])


@pytest.mark.parametrize("key", ["strategy_sha256", "seed", "hands", "learn_first", "stack",
                                 "opponents_from", "solve", "solve_from", "gaps"])
def test_results_that_differ_in_anything_are_not_compared(setup, tmp_path, key):
    for name, player in (("first", "adapting"), ("second", "candidate")):
        sessions.save(tmp_path / name, setup, compare(setup, ["maniac"], [player], 2, 1),
                      opponents_from="own", solve=False, solve_from=None, gaps="nearest")
    paths = [tmp_path / "first", tmp_path / "second"]
    sessions.load_together(paths)
    saved = json.loads(paths[1].read_text())
    saved[key] = 8 if key == "hands" else "another"
    paths[1].write_text(json.dumps(saved))
    with pytest.raises(ValueError, match=f"same cards.*: {key}"):
        sessions.load_together(paths)


def test_older_results_with_solving_were_solved_from_the_turn(setup, tmp_path):
    paths = [tmp_path / "old", tmp_path / "new"]
    for path, player, more in zip(paths, ("adapting", "candidate"), ({}, {"solve_from": "turn"})):
        results = compare(setup, ["maniac"], [player], 2, 1)
        sessions.save(path, setup, results, solve=True, **more)
    sessions.load_together(paths)
    sessions.save(paths[1], setup, results, solve=True, solve_from="flop")
    with pytest.raises(ValueError, match="same cards.*: solve_from"):
        sessions.load_together(paths)


def test_older_results_had_the_full_stack(setup, tmp_path):
    paths = [tmp_path / "old", tmp_path / "new"]
    for path, player in zip(paths, ("adapting", "candidate")):
        sessions.save(path, setup, compare(setup, ["maniac"], [player], 2, 1))
    details = json.loads(paths[0].read_text())
    assert details.pop("stack") == STACK
    paths[0].write_text(json.dumps(details))
    sessions.load_together(paths)


def test_results_from_different_code_give_a_warning(setup, tmp_path, capsys):
    for name, player in (("first", "adapting"), ("second", "candidate")):
        sessions.save(tmp_path / name, setup, compare(setup, ["maniac"], [player], 2, 1))
    paths = [tmp_path / "first", tmp_path / "second"]
    sessions.load_together(paths)
    assert not capsys.readouterr().err
    paths[1].write_text(json.dumps(json.loads(paths[1].read_text()) | {"commit": "older"}))
    sessions.load_together(paths)
    assert "different code" in capsys.readouterr().err


def test_learning_first_uses_other_cards_on_each_side_and_spares_fixed_models(
        setup, monkeypatch):
    seeds, made = [], []
    real, average = sessions.train, sessions.PLAYERS["average-model"]
    monkeypatch.setattr(sessions, "train", lambda *args: seeds.append(args[-1]) or real(*args))
    monkeypatch.setitem(sessions.PLAYERS, "average-model",
                        lambda s: made.append(average(s)) or made[-1])
    setup = replace(setup, average=OpponentModel(setup.prior), learn_first=6)
    setup.session("average-model", "maniac", 0)
    assert len(set(seeds)) == 2
    assert [bot.model.hands for bot in made] == [0, 0]


def test_learn_first_option(command, tmp_path, capsys):
    command(calibrate, *PUBLISHED, "--hands", "40", "--workers", "1")
    saved = tmp_path / "result.json"
    command(sessions, *SHORT, *PUBLISHED, "--players", "adapting", "--learn-first", "6",
            "--save", str(saved))
    assert json.loads(saved.read_text())["learn_first"] == 6
    with pytest.raises(SystemExit):
        command(sessions, *SHORT, "--learn-first", "-1")
    assert "cannot be negative" in capsys.readouterr().err


@pytest.mark.parametrize("first", ["turn", "flop"])
def test_solving_sessions_load_the_stored_habits(command, tmp_path, monkeypatch, first):
    quick = SearchSettings(first, flop_rounds=1, turn_rounds=1, turn_cards=1, river_rounds=1)
    monkeypatch.setattr(cli, "SearchStrategy", lambda base, _=None: SearchStrategy(base, quick))
    command(calibrate, *PUBLISHED, "--hands", "40", "--workers", "1")
    saved = tmp_path / "result.json"
    command(sessions, *SHORT, *PUBLISHED, "--players", "adapting", "--solve", first,
            "--save", str(saved))
    assert json.loads(saved.read_text())["solve_from"] == first


def test_calibrating_a_trained_strategy_refuses_gaps(command, capsys):
    with pytest.raises(SystemExit):
        command(calibrate, "--trained", "ours", "--gaps", "uniform")
    assert "not allowed with" in capsys.readouterr().err and not command.made


def test_the_current_folder_has_a_name_too(tmp_path, monkeypatch):
    (tmp_path / "ours").mkdir()
    monkeypatch.chdir(tmp_path / "ours")
    args = Namespace(trained=Path("."), gaps=None, solve="turn")
    assert cli.strategy_label(args) == "trained-ours-solve"
    assert cli.strategy_label(args, solve=False) == "trained-ours"


def test_the_players_use_the_chosen_settings(stub_strategy):
    chosen = AdaptSettings(cap=0.5)
    setup = Setup(stub_strategy, make_prior(), hands=0, adapt=chosen)
    setup.train_average_model()
    for player in ("adapting", "average-model", "exploiting"):
        assert sessions.PLAYERS[player](setup).settings == chosen
    assert sessions.PLAYERS["exploiting"](setup).solver.reading.settings == chosen


def test_slow_players_only_play_when_asked_for(stub_strategy, monkeypatch):
    class Stop(Exception):
        pass

    chosen = []

    def compare(setup, opponents, players, *rest):
        chosen.append(list(players))
        raise Stop

    monkeypatch.setattr(sessions, "compare", compare)
    monkeypatch.setattr(sessions, "make_strategy", lambda args: stub_strategy)
    monkeypatch.setattr(sessions, "load_prior", lambda *args: Prior({}, np.zeros((4, 4))))
    monkeypatch.setattr(sessions, "train", lambda model, *args: model)
    for extra in ([], ["--players", "adapting", "exploiting"]):
        monkeypatch.setattr("sys.argv", ["sessions", "--opponent", "maniac", "--workers", "1", *extra])
        with pytest.raises(Stop):
            sessions.main()
    assert chosen == [["baseline", "adapting", "average-model"], ["adapting", "exploiting"]]


def test_sessions_use_and_save_the_settings(command, tmp_path, monkeypatch):
    command(calibrate, *PUBLISHED, "--hands", "40", "--workers", "1")
    saved = tmp_path / "result.json"
    setups = []
    real = sessions.compare
    monkeypatch.setattr(sessions, "compare",
                        lambda setup, *args: setups.append(setup) or real(setup, *args))
    command(sessions, *SHORT, *PUBLISHED, "--players", "adapting", "--try", "worthwhile=100",
            "--save", str(saved))
    assert setups[0].adapt == AdaptSettings()
    kept = json.loads(saved.read_text())
    assert (kept["adapt"]["cap"], kept["adapt"]["evidence_needed"]) == (0.95, 10)
    changed = kept["candidate"][0]
    assert changed == kept["adapt"] | {"worthwhile": 100}

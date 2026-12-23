import json
import sys
from random import Random

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot import calibrate, sessions

from pokerbot.opponent_model import Prior
from pokerbot.opponents import OPPONENTS, GtoBot
from pokerbot.practice import HELD_OUT, PRACTICE, TUNING, WRONG_MODEL, LeakyBot, SwitchingBot
from pokerbot.sessions import Setup, average_gain, by_progress, compare, play_session, report, summary
from pokerbot.table import CALL, CHECK, FOLD, Action, Hand
from test_opponent_model import make_prior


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
    return Setup(stub_strategy, make_prior(), hands=12, seed=3)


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


def test_tuning_and_held_out_opponents_are_separate():
    assert not set(TUNING) & set(HELD_OUT)
    assert set(WRONG_MODEL) == set(PRACTICE)
    assert all(name != wrong for name, wrong in WRONG_MODEL.items())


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

    monkeypatch.setattr(setup, "_player", lambda player, opponent: Seen())
    setup.session("baseline", "maniac", 0)
    setup.session("adapting", "folds-too-much", 0)
    assert seen[:24] == seen[24:]


def test_same_result_with_any_number_of_workers(setup):
    setup.prepare_models(["maniac"], 1)
    args = (["maniac", "itself"], sessions.PLAYERS, 2)
    one = compare(setup, *args, 1)
    two = compare(setup, *args, 2)
    for opponent, played in one.items():
        assert set(played) == set(sessions.PLAYERS)
        for player, winnings in played.items():
            assert winnings.shape == (2, 12)
            assert (winnings == two[opponent][player]).all()


def test_fixed_players_use_the_model_they_are_named_for(setup):
    setup.prepare_models(["maniac", "folds-too-much"], 1)
    assert set(setup.models) == {"folds-too-much", "maniac", "average"}
    wrong = setup._player("wrong-model", "maniac")
    assert not wrong.learning and wrong.model.hands == 12
    assert wrong.model is not setup.models["folds-too-much"]
    adapting = setup._player("adapting", "maniac")
    assert adapting.learning and adapting.model.hands == 0


def test_range_is_worked_out_over_sessions():
    # Two sessions that disagree completely, however many hands each has.
    winnings = np.array([[100.0] * 500, [-100.0] * 500])
    result = summary(winnings)
    assert result.rate == 0 and result.hands == 2000
    assert result.margin == pytest.approx(196)
    parts = by_progress(np.tile([0.0] * 6 + [100.0] * 6, (3, 1)), 2)
    assert [part.rate for part in parts] == [0, 100]


def test_average_gain_weighs_opponents_equally():
    zero = np.zeros((3, 4))
    results = {"a": {"adapting": zero + 100, "baseline": zero},
               "b": {"adapting": zero - 50, "baseline": zero},
               "itself": {"adapting": zero - 999, "baseline": zero}}
    assert average_gain(results, "baseline", ["a", "b"]).rate == 25
    assert "average over 2 opponents" in report(results) and "+25.0" in report(results)


def test_report_names_every_comparison(setup):
    setup.prepare_models(["maniac"], 1)
    text = report(compare(setup, ["maniac"], sessions.PLAYERS, 2, 1))
    for player in ("baseline", "wrong-model", "average-model"):
        assert f"gain over {player}" in text
    assert "quarter" in text
    assert "gain" not in report(compare(setup, ["maniac"], ["baseline"], 2, 1))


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


def test_a_changed_baseline_needs_new_habits(tmp_path, stub_strategy):
    path = tmp_path / "habits.json"
    with pytest.raises(FileNotFoundError):
        calibrate.load_prior(stub_strategy, path)
    prior = make_prior()
    prior.fingerprint = calibrate.fingerprint(stub_strategy)
    prior.save(path)
    assert isinstance(calibrate.load_prior(stub_strategy, path), Prior)
    with pytest.raises(ValueError, match="changed"):
        calibrate.load_prior(StubStrategy(weak=(0.1, 0.8, 0.1)), path)


# Command lines


def test_commands(monkeypatch, capsys, tmp_path):
    made = []

    def make(gaps, thin_raises):
        made.append((gaps, thin_raises))
        return StubStrategy()

    for module in (calibrate, sessions):
        monkeypatch.setattr(module, "GtoStrategy", make)
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))

    def run(module, *args):
        monkeypatch.setattr(sys, "argv", ["pokerbot", *args])
        module.main()
        return capsys.readouterr().out

    assert "Saved" in run(calibrate, "--hands", "40", "--workers", "1", "--thin-raises", "call")
    saved = tmp_path / "out" / "result.json"
    output = run(sessions, "--opponent", "maniac", "--sessions", "2", "--hands", "8",
                 "--workers", "1", "--thin-raises", "call", "--save", str(saved))
    assert "maniac" in output and "gain over average-model" in output
    kept = json.loads(saved.read_text())["chips_per_hand_by_session_and_quarter"]
    assert np.array(kept["maniac"]["adapting"]).shape == (2, 4)
    assert made == [("nearest", "call")] * 2
    with pytest.raises(FileNotFoundError):  # the default play has habits of its own
        run(sessions, "--opponent", "maniac")
    with pytest.raises(SystemExit):
        run(sessions, "--sessions", "1")

"""Choosing between the three models, and how far to trust them."""

import copy
import math

import numpy as np
import pytest

from pokerbot.adapting import opponent_model
from pokerbot.adapting.beliefs import Beliefs, LearningSettings
from pokerbot.adapting.leak_model import LeakModel, leaking
from pokerbot.adapting.opponent_model import PLENTY, POTS, OpponentModel, _scores
from pokerbot.adapting.player_types import NEAR_BASELINE, hand_steps, kind_of, player_types
from pokerbot.game.boards import board_table
from pokerbot.game.public import PublicState, record_hand
from pokerbot.game.table import CALL, CHECK, FOLD, STACK, Hand
from players import (
    EVEN, TYPES, Caller, Fixed, Limper, OfType, OneSize, OnlyInSmallPots, Passive, Stranger,
    hands_against, leaks_of, learned, make_prior, play, raise_to, raised,
)


def test_no_evidence_means_no_trust():
    assert OpponentModel(make_prior()).trust == 0


def test_old_evidence_fades():
    model = OpponentModel(make_prior(), LearningSettings(memory_hands=10))
    folding, calling = Fixed(0.95, 0.0), Fixed(0.0, 0.0)
    for opponent in (folding, calling):
        for record in hands_against(opponent, 120):
            model.learn(record)
    # The first opponent folded nearly every hand, and this one none.
    assert model.models["leaks"].leak(raised(), 1)[0, 0] < 0.4


def test_fading_shows_at_once():
    leaks = leaks_of(Fixed(0.9, 0.0), 40)
    before = leaks.leak(PublicState(1), 1)[0, 1]
    leaks.fade(0.0)
    assert leaks.leak(PublicState(1), 1) == pytest.approx(LeakModel(make_prior()).leak(PublicState(1), 1))
    assert before > leaks.leak(PublicState(1), 1)[0, 1] + 0.3


def test_a_change_of_style_is_noticed():
    def expected_folds():
        return EVEN @ model.chances(PublicState(1), 1, EVEN)[:, 0]

    model = learned(Fixed(0.9, 0.0), 150)
    assert model.trust == 1 and model.resets == 0 and expected_folds() > 0.7
    for record in hands_against(Fixed(0.0, 0.6), 60, seed=2):
        model.learn(record)
    assert model.resets > 0  # it threw away most of what it had learned
    # Then it learns the new style.
    for record in hands_against(Fixed(0.0, 0.6), 60, seed=3):
        model.learn(record)
    assert expected_folds() < 0.2 and model.trust == 1


def test_a_reset_makes_a_model_forget_most():
    model = learned(Fixed(0.9, 0.0), 40)
    before = np.abs(model.models["leaks"]._logs["blind"]).max()
    model._judge("leaks", np.array([-1000.0]))
    assert np.abs(model.models["leaks"]._logs["blind"]).max() == pytest.approx(0.1 * before)
    assert model.gains["leaks"] == 0 and model.resets == 1


def test_the_model_uses_only_what_a_player_can_see():
    """Two hands that differ only in folded cards and undealt cards teach the same."""
    models = []
    for deck in ("As Ah 7s 2h Kc 8d 9h Js 3c", "As Ah Qs Qh Kc 8d 9h 4s 5c"):
        hand = Hand(deck.split(), 0)
        for action in (raise_to(300), CALL, CHECK, raise_to(400), FOLD):
            hand.act(action)
        record = record_hand(hand, 0)
        assert record.shown is None
        assert "Qs" not in repr(record) and "7s" not in repr(record) and "Js" not in repr(record)
        model = OpponentModel(make_prior())
        model.learn(record)
        models.append(model)
    first, second = models
    assert first.gains == second.gains
    assert (first.models["strength"]._facing == second.models["strength"]._facing).all()


def test_shown_cards_are_kept_at_a_showdown():
    record = record_hand(play(raise_to(STACK), CALL, button=0), 0)
    assert record.shown == ("7s", "2h")
    model = OpponentModel(make_prior())
    model.learn(record)
    assert all(math.isfinite(gain) for gain in model.gains.values())


@pytest.mark.parametrize("better", ["types", "leaks", "strength"])
def test_the_model_that_predicts_better_is_used(better):
    model = OpponentModel(make_prior())
    model.gains = dict.fromkeys(model.models, 1.0) | {better: 2.0}
    assert model.best == better
    if better != "types":  # the type model says itself how far it can be trusted
        assert model.trust == pytest.approx(2 / 3)
    state = PublicState(1)
    assert (model.chances(state, 1, EVEN) == model.models[better].chances(state, 1, EVEN)).all()
    model.models["strength"].seen["facing a bet"] = 30
    assert model.evidence("preflop blind") == (30 * model.settings.strength_share if better == "strength" else PLENTY)
    # A leak is compared with the same strong play without it, and the others with the baseline's habits.
    assert model.usual is (model.strong_play if better == "leaks" else model.prior)
    read = model.read((), 1, 0, ("As", "Ah"))
    assert read.beliefs is model.models[better]


def seen_as_strong(share: float) -> OpponentModel:
    model = OpponentModel(make_prior())
    model.models["types"].seen = 100
    chances = np.append(np.full(len(TYPES), (1 - share) / len(TYPES)), share)
    model.models["types"]._logs = np.log(chances + 1e-12)
    return model


@pytest.mark.parametrize("better", ["leaks", "strength"])
def test_who_seems_strong_has_to_differ_from_strong_play_before_the_bot_adapts(better):
    """Strong players differ a little from each other, and shifting for that only costs."""
    trust = {}
    for strong in (0.0, 0.5, 1.0):
        model = seen_as_strong(strong)
        for gain in (1.5, 100):
            model.gains = dict.fromkeys(model.models, 0.0) | {better: gain}
            for leak in (0, 4, 5.5, 7):
                model.over_strong[better] = leak
                trust[strong, gain, leak] = model.trust
    for strong, expected in (
            (0.0, [1, 1, 1, 1]), (0.5, [0.5, 0.5, 0.75, 1]), (1.0, [0, 0, 0.5, 1])):
        for gain, most in ((1.5, 0.5), (100, 1)):
            found = [trust[strong, gain, leak] for leak in (0, 4, 5.5, 7)]
            assert found == pytest.approx(np.minimum(expected, most), abs=1e-6), (strong, gain)


@pytest.mark.parametrize("other, third", [("leaks", "strength"), ("strength", "leaks")])
@pytest.mark.parametrize("strong, leak, used", [
    (0.4, 4.0, ("types", 0.6)), (0.4, 7.0, ("types", 0.6)),  # a weak player's type says more
    (0.6, 4.0, ("types", 0.4)),  # the other is trusted as much, but not more
    (0.6, 5.0, ("other", 0.6)),
    (0.999, 4.0, ("types", 0.0)), (0.999, 6.0, ("other", 0.67)),
])
def test_a_large_leak_goes_before_the_type_of_a_strong_player(other, third, strong, leak, used):
    """The strong type learns the leak too and may predict best, but the bot doesn't adapt to it."""
    model = seen_as_strong(strong)
    model.gains = {"types": 9.0, other: 8.0, third: 1.0}
    model.over_strong = {other: leak, third: 0.0}
    assert model.best == (other if used[0] == "other" else "types")
    assert model.trust == pytest.approx(used[1], abs=0.01)


def test_each_model_is_compared_with_strong_play_before_it_learns_from_the_hand():
    records = hands_against(Fixed(0.2, 0.5), 3)
    model, keep = OpponentModel(make_prior()), math.exp(-1 / LearningSettings().strong_memory)
    expected = dict.fromkeys(model.over_strong, 0.0)
    for record in records:
        strong = _scores(model.strong_play, record)[0]
        for name in expected:
            learner = copy.deepcopy(model.models[name])
            learner.fade(math.exp(-1 / LearningSettings().memory_hands))
            for gain in _scores(learner, record)[0] - strong:
                expected[name] = expected[name] * keep + gain
        model.learn(record)
    assert model.over_strong == pytest.approx(expected) and min(map(abs, expected.values())) > 0.01


def test_a_dropped_read_loses_its_lead_over_strong_play_but_not_its_lag():
    model = OpponentModel(make_prior())
    model.over_strong = {"leaks": 20.0, "strength": -20.0}
    for name in model.over_strong:
        model._judge(name, np.array([-5.0]))
    assert model.resets == 2 and model.over_strong == {"leaks": 0.0, "strength": -20.0}


def test_the_bot_mostly_trusts_its_picture_of_people_after_one_hand():
    trust = [learned(OfType(name, 1), 1).trust for name in TYPES]
    assert 0.7 < np.mean(trust) < 0.95


@pytest.mark.parametrize("share", [0.33, 0.5, 1.0])
def test_a_weak_player_who_uses_one_size_is_mostly_still_seen_as_weak(share):
    """Only one in fifty real people makes 90% of their bets with the same size, so the bot errs with a few of them."""
    trust = [learned(OneSize(name, 1, share), 40).trust for name in TYPES]
    assert np.mean(trust) > 0.7 and np.median(trust) > 0.95


def test_other_bet_sizes_of_a_strong_player_are_not_taken_for_a_leak():
    """The other models soon predict such a player better than the prior does, but not better than
    strong play. In the test of the full bot, adapting to them cost 20 big blinds per 100 hands."""
    for seed in range(4):
        model, trust, led = OpponentModel(make_prior()), [], []
        for record in hands_against(Stranger(seed), 150, seed):
            model.learn(record)
            trust.append(model.trust)
            led.append(max(model.gains["leaks"], model.gains["strength"]))
        assert max(led[50:]) > 5 + LearningSettings().trust_needed, seed  # was enough before
        assert np.mean(trust[50:]) < 0.05 and max(trust[100:]) < 0.05, seed


def test_another_way_to_open_is_not_taken_for_a_leak():
    """Strong strategies differ most there. Adapting to `big` for that cost 5.7 big blinds per 100 hands."""
    for seed in range(3):
        model, trust = OpponentModel(make_prior()), []
        for record in hands_against(Limper(NEAR_BASELINE, seed), 150, seed):
            model.learn(record)
            trust.append(model._trust_in("leaks"))
        assert np.mean(trust[50:]) < 0.05, seed
        # But it knows which hands they go on with.
        assert model.models["leaks"].leak(PublicState(1), 1)[1, 2] > 0.4, seed


class KnownPassive(Beliefs):
    """What someone expects who knows that player."""

    def chances(self, state, seat, weights):
        kind, size = kind_of(state, seat)
        strong = player_types(make_prior()).strong_rules(kind, size, state.can_raise(seat))[:, 0]
        return (leaking(1, 0.4) @ strong).T[hand_steps(state.board)]


def answer_to_a_late_bet(beliefs):
    """How often they fold to a bet on the river, and hold a strong hand if they call, on four boards."""
    answers = []
    for board in ("2c 7d 9h Js 3c", "Ac Kd 8h 8s 4c", "Ts 9s 5h 2d Qc", "6c 6d Jh 3s 7c"):
        hand = play(raise_to(300), CALL, CHECK, raise_to(300), CALL, CHECK, raise_to(800), CALL, CHECK,
                    cards=f"5d 4d Kh Qh {board}", button=0)
        view = hand.view()
        read = beliefs.read(view.history, 0, 0, view.hole)
        chances = read.answers(read.state.after_raise(0, 1500))
        folds, calls, _ = chances.sum(axis=0)
        answers.append((folds, chances[board_table(view.board).strength > 0.85, 1].sum() / calls))
    return np.mean(answers, axis=0)


def test_who_folds_less_because_they_hold_more_is_not_taken_for_someone_who_calls_too_much():
    """Strong players who seldom raise still hold strong hands when they check and call. The bot took their
    calls for a leak and bet too much, which cost it 40 big blinds per 100 hands."""
    found = []
    for seed in range(2):
        model = learned(Passive(NEAR_BASELINE, seed), 200, seed)
        assert model.best not in ("types", "strength") and model.trust == 1
        found.append(answer_to_a_late_bet(model))
    truth, usual = (answer_to_a_late_bet(beliefs) for beliefs in (KnownPassive(), model.strong_play))
    assert truth[0] < usual[0] and truth[1] > 2 * usual[1]
    assert np.mean(found, axis=0) == pytest.approx(truth, abs=0.03)


@pytest.mark.parametrize("limit", [700, 1000, 1500])
def test_a_habit_that_only_shows_in_small_pots_is_not_expected_in_big_ones(limit):
    """Others can fake a habit while it is cheap. Someone who did that won up to 176 big blinds per 100 hands on the
    river from a bot that expected it in big pots too."""
    small, big = [], []
    for seed in range(3):
        model = learned(OnlyInSmallPots(Passive, limit, seed), 250, seed)
        small.append(model.trust_in_pot(400))
        big.append(model.trust_in_pot(3000))
    assert np.mean(small) > 0.8 and np.mean(big) < 0.5


@pytest.mark.parametrize("habit", [Passive, Caller])
def test_a_habit_that_always_shows_is_expected_in_big_pots(habit):
    for seed in range(3):
        model = learned(habit(NEAR_BASELINE, seed), 250, seed)
        assert model.trust == 1 and model.trust_in_pot(3000) > 0.9, seed


@pytest.mark.parametrize("best", ["types", "leaks", "strength"])
def test_the_trust_in_big_pots_follows_bayes(monkeypatch, best):
    model, every = OpponentModel(make_prior()), {"types": 0.8, "leaks": 0.4, "strength": 0.6}[best]
    monkeypatch.setattr(opponent_model, "EVERY_POT", {"types": 0.8, "leaks": 0.4, "strength": 0.6})
    monkeypatch.setattr(OpponentModel, "best", best)
    monkeypatch.setattr(OpponentModel, "trust", 0.5)
    monkeypatch.setattr(opponent_model, "POTS", (1000, 2000))
    each = (1 - every) / 2
    model.by_pot[best] = np.zeros(3)  # up to 1000, up to 2000 and more
    before = [model.trust_in_pot(pot) for pot in (100, 1500, 9000)]
    assert before == pytest.approx([0.5, 0.5 * (each + every), 0.5 * every])
    # What they did in pots of 1000 to 2000 was 6 times likelier with strong play, and what they did in smaller
    # ones likelier with the habit, which says nothing about where it ends.
    model.by_pot[best][:] = 3.0, -math.log(6), 0
    likely = np.array([each, each / 6, every / 6])
    likely /= likely.sum()
    assert model.trust_in_pot(1500) == pytest.approx(0.5 * likely[1:].sum())
    assert model.trust_in_pot(9000) == pytest.approx(0.5 * likely[2])
    # A pot of exactly one of the sizes still counts as that size.
    assert model.trust_in_pot(1000) == pytest.approx(0.5)
    assert model.trust_in_pot(1001) == model.trust_in_pot(2000) < 0.5


def test_only_the_types_are_expected_in_big_pots_from_the_start(monkeypatch):
    """What weak players do in big pots is known from real people. Who plays well otherwise may only pretend."""
    monkeypatch.setattr(OpponentModel, "trust", 1.0)
    trust = {}
    for best in ("types", "leaks", "strength"):
        monkeypatch.setattr(OpponentModel, "best", best)
        trust[best] = OpponentModel(make_prior()).trust_in_pot(2 * STACK)
    assert trust["types"] > 0.9 and trust["leaks"] == trust["strength"] == pytest.approx(0.5)


def test_each_action_counts_for_the_pot_with_the_bet_to_call():
    model = OpponentModel(make_prior())
    # The other player checks three times with 600 in the middle, and calls a bet of 600 on the river.
    hand = play(raise_to(300), CALL, CHECK, CHECK, CHECK, CHECK, CHECK, raise_to(600), CALL,
                cards="5d 4d Kh Qh 2c 7d 9h Js 3c", button=0)
    record = record_hand(hand, 0)
    model.learn(record)
    keep = math.exp(-1 / model.settings.strong_memory)
    for name in model.models:
        fresh = OpponentModel(make_prior())
        decisions = _scores(fresh.models[name], record)[1]
        assert [state.pot(1) for state, *_ in decisions] == [600, 600, 600, 600, 1800]
        gains = []
        for state, weights, action, chance in decisions:
            strong = fresh.strong_play.chances(state, 1, weights)[:, action]
            gains.append(math.log(chance / (weights @ strong)))
        found = dict.fromkeys(range(len(POTS) + 1), 0.0)
        found[POTS.index(700)] = sum(gain * keep ** (4 - n) for n, gain in enumerate(gains[:4]))
        found[POTS.index(2000)] = gains[4]
        assert model.by_pot[name] == pytest.approx(list(found.values())), name


def test_strong_play_itself_says_nothing_about_pots():
    """The leak model without a leak plays the same, so nothing speaks for one size of pot or another."""
    model = OpponentModel(make_prior())
    real = model.models["leaks"].by_step
    model.models["leaks"].by_step = lambda state, seat, leaks=True: real(state, seat, False)
    for record in hands_against(OfType(NEAR_BASELINE, 1), 30):
        model.learn(record)
    assert model.by_pot["leaks"] == pytest.approx(0, abs=1e-9)


def test_what_was_seen_of_pots_is_mostly_dropped_with_a_wrong_read():
    model = OpponentModel(make_prior())
    model.by_pot["leaks"][:] = 5.0
    model._judge("leaks", np.array([-100.0]))
    assert model.by_pot["leaks"] == pytest.approx(0.5) and model.by_pot["types"] == pytest.approx(0)


def test_a_strong_player_with_a_large_leak_is_adapted_to():
    """They seem closer to the baseline than to any type of weak player."""
    trust = [learned(Caller(NEAR_BASELINE, seed), 120, seed).trust for seed in range(4)]
    assert np.mean(trust) > 0.6


def test_the_type_model_starts_with_no_opinion_and_no_trust():
    model = OpponentModel(make_prior())
    likely = model.models["types"].likely()
    assert model.best == "types" and model.trust == 0
    assert likely[NEAR_BASELINE] == pytest.approx(LearningSettings().near_baseline)
    assert sum(likely.values()) == pytest.approx(1) and set(likely) == {*TYPES, NEAR_BASELINE}


def test_the_types_have_a_head_start_on_the_other_models():
    model = OpponentModel(make_prior())
    lead = LearningSettings().type_head_start
    assert lead > 0 and model.gains == {"types": lead, "leaks": 0, "strength": 0}


def test_types_are_given_up_when_another_model_predicts_better():
    model = OpponentModel(make_prior())
    model.gains = {"types": 0.5, "leaks": 0.0, "strength": 5.0}
    assert model.best == "strength"
    assert model.trust == pytest.approx(1 - LearningSettings().near_baseline)
    model.over_strong["strength"] = 7.0
    assert model.trust == pytest.approx(1)

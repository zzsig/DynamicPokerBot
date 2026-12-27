import copy
import math
from random import Random

import numpy as np
import pytest

from pokerbot import opponent_model
from pokerbot.adaptive import AdaptSettings
from pokerbot.boards import HOLDS, board_table, combo_index
from pokerbot.cards import COMBOS
from pokerbot.match import play_hand
from pokerbot.opponent_model import (
    EVERY_POT, LOOSENESS, POTS, Beliefs, LeakModel, LearningSettings, OpponentModel, Prior,
    StrengthModel, TypeModel, _scores, _softmax, follow, habit_chances, leaking, legal_mask, normalize,
    shown_chance, style_likelihood, style_means)
from pokerbot.opponents import OPPONENTS, StyleBot
from pokerbot.player_types import (
    BLIND, LEAKS, NEAR_BASELINE, SAMPLES, SPOTS, STEPS, hand_steps, kind_of, player_types, spot_of,
    taste_chances)
from pokerbot.public import HandRecord, PublicState
from pokerbot.sessions import record_hand
from pokerbot.table import (
    CALL, CHECK, FOLD, STACK, Action, BoardDealt, Hand, PlayerActed)

SITUATIONS = [
    "preflop blind", "preflop free", "preflop bet large", "preflop bet all-in",
    "flop free after calling", "flop bet medium", "river bet small"]
EVEN = np.ones(len(COMBOS)) / len(COMBOS)


def make_prior(fold=0.4, up=0.2):
    rates = {}
    for name in SITUATIONS:
        rates[name] = normalize(np.array([fold, 1 - fold - up, up]), legal_mask(name))
    return Prior(rates, np.zeros((len(LOOSENESS), len(LOOSENESS))), "test")


class Fixed:
    """Folds, checks or calls, and raises to three times the bet at fixed rates."""

    def __init__(self, fold, up):
        self.fold, self.up = fold, up

    def new_hand(self):
        pass

    def act(self, view, rng):
        draw = rng.random()
        if view.can_raise and draw < self.up:
            return view.raise_to(3 * max(view.street_bets) or 200)
        return FOLD if view.to_call and draw < self.up + self.fold else view.passive


def hands_against(opponent, count, seed=1, me=None):
    """Records of finished hands, seen from seat 0."""
    me = me or Fixed(0.1, 0.4)
    for number in range(count):
        rng = Random(f"{seed}-{number}")
        hand = Hand.deal(rng, number % 2)
        play_hand(hand, (me, opponent), (rng, rng))
        yield record_hand(hand, 0)


# How likely each hand is to act in each way


@pytest.mark.parametrize("rates", [(0.5, 0.3, 0.2), (0.0, 0.7, 0.3), (0.9, 0.1, 0.0)])
@pytest.mark.parametrize("bluff, loose", [(0.1, 0.1), (0.9, 0.3), (0.0, 1.0)])
def test_chances_match_the_rates_on_average(rates, bluff, loose):
    table = board_table(("2c", "7d", "9h", "Js", "3c"))
    weights = np.random.default_rng(1).random(len(COMBOS)) * table.possible
    weights /= weights.sum()
    chances = habit_chances(weights, table.order, np.array(rates), bluff, loose)
    assert weights @ chances == pytest.approx(rates)
    assert chances.min() >= -1e-12 and chances.sum(axis=1) == pytest.approx(1)


def test_strong_hands_raise_and_weak_hands_fold():
    table = board_table(())
    chances = habit_chances(EVEN, table.order, np.array([0.4, 0.4, 0.2]), 0.0, 0.0)
    aces, seven_two = combo_index(("As", "Ah")), combo_index(("7s", "2h"))
    assert chances[aces, 2] == pytest.approx(1) and chances[seven_two, 0] == pytest.approx(1)


# The prior


def test_prior_is_saved_and_loaded(tmp_path):
    prior = make_prior()
    prior.save(tmp_path / "habits.json")
    loaded = Prior.load(tmp_path / "habits.json")
    assert loaded.fingerprint == "test"
    assert all((loaded.rates(name) == prior.rates(name)).all() for name in SITUATIONS)
    assert (loaded.bluff, loaded.loose) == (prior.bluff, prior.loose)


def test_prior_for_a_new_situation_uses_the_group_average():
    prior = make_prior(fold=0.4, up=0.2)
    assert prior.rates("turn bet large")[0] == pytest.approx(0.4, abs=0.1)
    assert prior.rates("turn free after calling")[0] == 0
    assert prior.rates("turn raised all-in")[2] == 0
    assert Prior({}, np.zeros((4, 4))).rates("turn bet large").sum() == pytest.approx(1)


# Following a hand


def test_follow_removes_known_cards_and_keeps_weights_valid():
    record = next(r for r in hands_against(Fixed(0.0, 0.3), 50) if r.shown)
    weights, decisions = follow(make_prior(), record.history, record.button, 0, record.hole)
    assert weights.sum() == pytest.approx(1) and weights.min() >= 0
    board = [card for event in record.history if hasattr(event, "cards") for card in event.cards]
    for i in np.flatnonzero(weights):
        assert not set(COMBOS[i]) & set((*record.hole, *board))
    assert weights[combo_index(record.shown)] > 0
    assert decisions and all(0 < chance <= 1 for *_, chance in decisions)
    assert all(before.sum() == pytest.approx(1) for _, before, _, _ in decisions)


def test_no_shown_hand_is_called_impossible():
    weights = np.zeros(len(COMBOS))
    weights[combo_index(("As", "Ah"))] = 1
    assert shown_chance(weights, ("7s", "2h")) == pytest.approx(0.1 / 1326)
    assert shown_chance(weights, ("As", "Ah")) == pytest.approx(0.9 + 0.1 / 1326)


def test_a_raise_makes_strong_hands_more_likely():
    hand = Hand("As Ah Ks Kh 2c 7d 9h Js 3c".split(), 1)
    hand.act(Action("raise", 300))
    sharp = make_prior()
    sharp.bluff = 0.1
    weights, _ = follow(sharp, tuple(hand.history), 1, 0, ("8s", "7h"))
    assert weights[combo_index(("Kd", "Kc"))] > 5 * weights[combo_index(("4d", "2c"))]


# Leaks


RIVER = ("2c", "7d", "9h", "Js", "3c")


def river(bet=0):
    """Seat 1 acts on the river, after a bet of seat 0 or with a free check."""
    state = PublicState(0)
    state.street, state.board = "river", RIVER
    state.bets, state.paid = [0, 0], [600, 600]
    return state.after_raise(0, bet) if bet else state


def raised():
    """Seat 1 answers a raise before the flop."""
    return PublicState(0).after_raise(0, 300)


def leaks_of(opponent, hands, seed=1):
    model = LeakModel(make_prior())
    for record in hands_against(opponent, hands, seed):
        model.learn(record, follow(model, record.history, record.button, 0, record.hole)[1])
    return model


def test_a_leak_turns_the_same_share_of_actions_into_others_with_every_hand():
    before = np.array([0.5, 0.2, 0.3])
    assert (leaking(1, 1) == np.eye(3)).all()
    assert leaking(0.4, 1) @ before == pytest.approx([0.2, 0.5, 0.3])  # 60% of the folds become calls
    assert leaking(1, 0.4) @ before == pytest.approx([0.5, 0.38, 0.12])
    assert leaking(2, 1) @ before == pytest.approx([0.6, 0.1, 0.3])  # half of the calls become folds
    assert leaking(1, 2) @ before == pytest.approx([0.5, 0.1, 0.4])
    assert leaking(0.4, 2) @ before == pytest.approx([0.2, 0.25, 0.55])
    for folds in LeakModel.FACTORS:
        for raises in LeakModel.FACTORS:
            assert leaking(folds, raises).sum(axis=0) == pytest.approx(1)
            assert leaking(folds, raises).min() >= 0


def test_the_leak_model_starts_close_to_strong_play():
    model = LeakModel(make_prior())
    for state in (raised(), river(), river(600)):
        assert model.leak(state, 1).sum(axis=0) == pytest.approx(1)
        assert model.leak(state, 1).diagonal().min() > 0.75
        difference = model.by_step(state, 1) - model.by_step(state, 1, leaks=False)
        assert 0 < np.abs(difference).max() < 0.15


def test_leak_chances_are_valid_everywhere():
    model = LeakModel(make_prior())
    for record in hands_against(OPPONENTS["random"](), 40):
        _, decisions = follow(model, record.history, record.button, 0, record.hole)
        for state, weights, _, _ in decisions:
            chances = model.chances(state, 1, weights, board_table(state.board))
            assert chances.min() >= 0 and chances.sum(axis=1) == pytest.approx(1)
            assert (chances[:, legal_mask(state.situation(1)) == 0] == 0).all()
        model.learn(record, decisions)


def test_a_hidden_hand_is_weighed_by_the_hands_that_were_likely_and_a_shown_one_is_known():
    state, weights = river(600), np.random.default_rng(1).random(len(COMBOS))
    weights *= board_table(RIVER).possible
    weights /= weights.sum()
    steps, shown = hand_steps(RIVER), ("Jc", "9c")
    kind, size = kind_of(state, 1)
    strong = player_types(make_prior()).strong_rules(kind, size)
    for cards in (None, shown):
        hands = weights if cards is None else np.eye(len(COMBOS))[combo_index(shown)]
        for action in range(3):
            model = LeakModel(make_prior())
            model.learn(HandRecord(0, 0, ("As", "Ah"), (), cards), [(state, weights, action, 0.5)])
            logs = model._logs[spot_of(kind)]
            for strategy, number in ((0, 0), (1, 10), (3, 48)):
                leak = leaking(LeakModel.FACTORS[number // 7], LeakModel.FACTORS[number % 7])
                chance = hands @ (leak @ strong[:, strategy][:, steps])[action]
                assert logs[strategy, number] == pytest.approx(math.log(chance))


def test_what_a_spot_says_about_leaks_follows_bayes():
    """Compare with going through every leak that could show in most spots, one by one."""
    model, rng = LeakModel(make_prior()), np.random.default_rng(1)
    for spot in SPOTS[:4]:
        model._logs[spot] = rng.normal(0, 2, model._logs[spot].shape)
    tied = [spot for spot in SPOTS if spot != BLIND]
    expected = {spot: np.zeros(model._logs[spot].shape) for spot in tied}
    expected[BLIND] = np.exp(model._logs[BLIND]) * model._start
    for common, start in enumerate(model._start):
        fits = {spot: np.exp(model._logs[spot]) * model._local[common] for spot in tied}
        for spot in tied:
            others = math.prod(fits[other].sum() for other in tied if other != spot)
            expected[spot] += start * others * fits[spot]
    for spot, chances in model._shares().items():
        assert chances == pytest.approx(expected[spot] / expected[spot].sum())


def test_the_starting_chances_add_up_and_favour_simple_leaks():
    model = LeakModel(make_prior())
    chance = dict(zip([(f, r) for f in range(-3, 4) for r in range(-3, 4)], model._start))
    assert sum(chance.values()) == pytest.approx(1) and chance[0, 0] == model.LEAKY
    assert model._local.sum(axis=1) == pytest.approx(1)
    assert chance[1, 0] > chance[2, 0] > chance[3, 0] > chance[3, 3]
    assert chance[2, 0] > chance[1, 1] and chance[2, 0] == pytest.approx(chance[-2, 0])


def test_a_leak_carries_over_to_other_spots_until_they_show_something_else():
    model, record = LeakModel(make_prior()), HandRecord(0, 1, ("As", "Ah"), (), None)
    start, bet = model.leak(river(600), 1)[0, 1], river(600)
    for _ in range(40):
        model.learn(record, [(raised(), EVEN, 0, 0.4)])
    assert model.leak(raised(), 1)[0, 1] > 0.6  # most of the calls became folds
    carried = model.leak(bet, 1)[0, 1]
    assert start + 0.2 < carried < model.leak(raised(), 1)[0, 1]
    weights = board_table(RIVER).possible / board_table(RIVER).possible.sum()
    for _ in range(40):
        model.learn(record, [(bet, weights, 1, 0.4)])
    assert model.leak(bet, 1)[0, 1] < 0.05 and model.leak(bet, 1)[0, 0] < 0.5
    assert model.leak(raised(), 1)[0, 1] > 0.6


def test_a_leak_in_one_spot_is_kept_apart_from_the_others():
    """Few people make the same mistake everywhere, so what one spot shows can differ from all others."""
    model, record = LeakModel(make_prior()), HandRecord(0, 1, ("As", "Ah"), (), None)
    weights = board_table(RIVER).possible / board_table(RIVER).possible.sum()
    for _ in range(40):
        for action in (0, 1, 1):  # about as often as strong players fold
            model.learn(record, [(river(600), weights, action, 0.4)])
        model.learn(record, [(raised(), EVEN, 0, 0.4)])
    assert model.leak(raised(), 1)[0, 1] > 0.6 and model.leak(river(600), 1)[0, 1] < 0.15


def test_the_first_action_of_a_hand_is_style_and_no_leak():
    model, record = LeakModel(make_prior()), HandRecord(0, 1, ("As", "Ah"), (), None)
    start, first = LeakModel(make_prior()), PublicState(1)
    for _ in range(40):
        model.learn(record, [(first, EVEN, 0, 0.4)])
    assert model.leak(first, 1)[0, 1] > 0.6
    # It is part of the strong play that the read is compared with, and says nothing about other spots.
    assert model.by_step(first, 1, leaks=False) == pytest.approx(model.by_step(first, 1))
    for state in (raised(), river(), river(600)):
        assert model.leak(state, 1) == pytest.approx(start.leak(state, 1))
        assert model.by_step(state, 1, leaks=False) == pytest.approx(start.by_step(state, 1, leaks=False))


def test_style_likelihood_prefers_the_right_style():
    hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 1)
    for action in [Action("raise", 300), CALL, *[CHECK, Action("raise", 300), CALL] * 3]:
        hand.act(action)
    table = style_likelihood(make_prior(), record_hand(hand, 0))
    assert table[-1].max() > table[0].max()  # 72 raised on every street: a loose raiser
    assert style_means(table)[0] > 0.5


# Strength


def test_strength_model_finds_the_limits():
    model = OpponentModel(make_prior(), LearningSettings(memory_hands=1e9)).models["strength"]
    opponent = StyleBot(call_above=0.5, raise_above=0.93, bluff=0, size=0.75)
    for record in hands_against(opponent, 300):
        model.learn(record, follow(model, record.history, record.button, 0, record.hole)[1])
    table = board_table(("2c", "7d", "9h", "Js", "3c"))
    state = PublicState(0)
    state.street, state.board = "river", ("2c", "7d", "9h", "Js", "3c")
    weights = table.possible / table.possible.sum()
    free = model.chances(state, 1, weights, table)
    bet = model.chances(state.after_raise(0, 300), 1, weights, table)
    weak, middle, strong = (int(np.argmin(np.abs(table.strength - x))) for x in (0.2, 0.87, 0.99))
    assert free[weak, 2] < 0.1 and free[strong, 2] > 0.9
    assert bet[weak, 0] > 0.9 and bet[middle, 1] > 0.8 and bet[strong, 2] > 0.5


def test_strength_model_chances_are_valid_everywhere():
    model = StrengthModel()
    records = list(hands_against(OPPONENTS["random"](), 40))
    for record in records:
        _, decisions = follow(model, record.history, record.button, 0, record.hole)
        for state, weights, _, _ in decisions:
            chances = model.chances(state, 1, weights, board_table(state.board))
            assert chances.min() >= -1e-12 and chances.sum(axis=1) == pytest.approx(1)
            mask = legal_mask(state.situation(1))
            assert (chances[:, mask == 0] == 0).all()
        model.learn(record, decisions)


# Both together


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
        return EVEN @ model.chances(PublicState(1), 1, EVEN, board_table(()))[:, 0]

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
        for action in (Action("raise", 300), CALL, CHECK, Action("raise", 400), FOLD):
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
    hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 0)
    hand.act(Action("raise", STACK))
    hand.act(CALL)
    record = record_hand(hand, 0)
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
    table = board_table(())
    assert (model.chances(state, 1, EVEN, table)
            == model.models[better].chances(state, 1, EVEN, table)).all()
    for _ in range(3):
        model.models["strength"].seen["facing a bet"] += 10
    assert model.evidence("preflop blind") == model.models[better].evidence("preflop blind")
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


def test_simple_rules_are_read_better_by_strength_than_by_leaks():
    strict, blind = OpponentModel(make_prior()), OpponentModel(make_prior())
    for record in hands_against(StyleBot(0.6, 0.9, 0, 0.75), 120):
        strict.learn(record)
    assert strict.gains["strength"] > strict.gains["leaks"]
    for record in hands_against(Fixed(0.2, 0.5), 120):
        blind.learn(record)
    assert blind.gains["leaks"] > 0 and blind.trust > 0


def test_a_higher_price_makes_more_hands_fold():
    model = StrengthModel()
    state = PublicState(0)
    state.street, state.board = "river", ("2c", "7d", "9h", "Js", "3c")
    state.bets, state.paid = [0, 0], [300, 300]
    table = board_table(state.board)
    weights = table.possible / table.possible.sum()
    folds = [weights @ model.chances(state.after_raise(0, bet), 1, weights, table)[:, 0]
             for bet in (100, 600, 3000)]
    assert folds[0] < folds[1] < folds[2]


def test_a_fold_when_checking_is_free_does_not_break_the_model():
    hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 0)
    hand.act(CALL)
    hand.act(FOLD)  # legal, though checking costs nothing
    model = OpponentModel(make_prior())
    model.learn(record_hand(hand, 0))
    assert all(math.isfinite(gain) for gain in model.gains.values())
    for record in hands_against(Fixed(0.9, 0.0), 60):
        model.learn(record)
    assert model.trust == 1


# Types


def learned(opponent, hands, seed=1, prior=None) -> OpponentModel:
    model = OpponentModel(prior or make_prior())
    for record in hands_against(opponent, hands, seed):
        model.learn(record)
    return model


TYPES = player_types(make_prior()).names[:-1]


class OfType:
    """A person of one type: one set of habits for each spot, picked by `seed`.

    The type near the baseline is played without a leak, by one of the strong strategies.
    """

    def __init__(self, name, seed, strategy=0):
        self.types, self.strategy = player_types(make_prior()), strategy
        rng = Random(f"person-{seed}")
        self.row = self.types.names.index(name)
        self.habits = {spot: rng.randrange(SAMPLES) for spot in SPOTS}

    def new_hand(self):
        pass

    def act(self, view, rng):
        state = PublicState(view.button)
        for event in view.history:
            state.apply(event)
        kind, size = kind_of(state, view.seat)
        step, can_raise = hand_steps(view.board)[combo_index(view.hole)], state.can_raise(view.seat)
        if self.row == len(TYPES):
            chances = self.types.near_rules(kind, size, can_raise)[:, self.strategy * LEAKS, step]
        else:
            chances = self.types.rules(kind, size, can_raise)[
                :, self.row, self.habits[spot_of(kind)], step]
        action = rng.choices(range(3), chances)[0]
        if action == 2:
            if view.street == "preflop":
                return view.raise_to(3 * max(view.street_bets))
            chances = self.types.bet_sizes(kind, size)[self.row, step]
            share = rng.choices((0.33, 0.55, 0.9, 1.5), chances)[0]
            return view.raise_to(max(view.street_bets) + round(share * (view.pot + view.to_call)))
        return FOLD if action == 0 else view.passive


def test_the_bot_mostly_trusts_its_picture_of_people_after_one_hand():
    trust = [learned(OfType(name, 1), 1).trust for name in TYPES]
    assert 0.7 < np.mean(trust) < 0.95


def test_people_of_a_common_type_are_recognized_within_25_hands():
    """Real groups overlap, so the right type only has to stand out from what it was before."""
    before = TypeModel(make_prior()).likely()
    after = {name: np.mean([list(learned(OfType(name, seed), 25, seed).models["types"].likely()[kind]
                                 for kind in (name, NEAR_BASELINE)) for seed in range(6)], axis=0)
             for name in TYPES}
    assert np.mean([chance for chance, _ in after.values()]) > 0.3
    assert all(chance > 1.5 * before[name] for name, (chance, _) in after.items())
    assert all(near < 0.25 for _, near in after.values())


def test_a_weak_player_is_soon_told_from_the_baseline():
    trust = [learned(OfType(name, seed), 25, seed).trust for name in TYPES for seed in range(2)]
    assert np.mean(trust) > 0.8


@pytest.mark.parametrize("strategy", range(4))
def test_a_strong_player_is_soon_recognized_and_stays_so(strategy):
    """Final test K: after 300 hands the bot still took one in six for a weak player."""
    for seed in range(2):
        model, near = TypeModel(make_prior()), []
        for record in hands_against(OfType(NEAR_BASELINE, seed, strategy), 150, seed):
            model.learn(record, None)
            near.append(model.shares[-1])
        assert min(near[60:]) > 0.9 and np.mean(near) > 0.75, seed


class OneSize(OfType):
    """Someone who makes every bet and raise after the flop with the same share of the pot."""

    def __init__(self, name, seed, share, strategy=0):
        super().__init__(name, seed, strategy)
        self.share = share

    def act(self, view, rng):
        action = super().act(view, rng)
        if action.kind != "raise" or view.street == "preflop":
            return action
        return view.raise_to(max(view.street_bets) + round(self.share * (view.pot + view.to_call)))


@pytest.mark.parametrize("share, strategy", [(0.33, 0), (0.5, 1), (0.5, 3), (1.0, 2), (1.5, 3)])
def test_a_strong_player_who_likes_one_size_is_recognized(share, strategy):
    """The bot took Slumbot for a weak player during 10,000 hands, because it nearly always bets half the pot."""
    for seed in range(2):
        model, near = TypeModel(make_prior()), []
        for record in hands_against(OneSize(NEAR_BASELINE, seed, share, strategy), 150, seed):
            model.learn(record, None)
            near.append(model.shares[-1])
        assert min(near[75:]) > 0.9, seed


@pytest.mark.parametrize("share", [0.33, 0.5, 1.0])
def test_a_weak_player_who_uses_one_size_is_mostly_still_seen_as_weak(share):
    """Only one in fifty real people makes 90% of their bets with the same size, so the bot errs with a few of them."""
    trust = [learned(OneSize(name, 1, share), 40).trust for name in TYPES]
    assert np.mean(trust) > 0.7 and np.median(trust) > 0.95


class Caller(OfType):
    """A strong player who calls with most of the hands that they should fold."""

    def act(self, view, rng):
        action = super().act(view, rng)
        return view.passive if action == FOLD and rng.random() < 0.8 else action


class Stranger(OfType):
    """A strong player whom the bot doesn't know, with larger raises and bets."""

    def __init__(self, seed):
        super().__init__(NEAR_BASELINE, seed)
        self.own = {spot: number % 4 for number, spot in enumerate(SPOTS)}

    def act(self, view, rng):
        state = PublicState(view.button)
        for event in view.history:
            state.apply(event)
        self.strategy = self.own[spot_of(kind_of(state, view.seat)[0])]
        action = super().act(view, rng)
        if action.kind != "raise":
            return action
        if view.street == "preflop":
            return view.raise_to(round(4.5 * max(view.street_bets)))
        return view.raise_to(max(view.street_bets) + round(1.5 * (view.pot + view.to_call)))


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


class Limper(OfType):
    """A strong player who often calls on the button with hands that others raise."""

    def act(self, view, rng):
        action = super().act(view, rng)
        first = view.street == "preflop" and view.pot == 150  # only the blinds
        return view.passive if first and action.kind == "raise" and rng.random() < 0.6 else action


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


def test_strong_play_follows_the_strategy_that_the_player_is_like():
    """The first and the last differ most, on the button. The others are too alike to tell in 150 hands."""
    def known(state):  # strategy, step of strength, action
        return player_types(make_prior()).strong_rules(*kind_of(state, 1)).transpose(1, 2, 0)

    new, first = LeakModel(make_prior()), PublicState(1)
    assert new.by_step(raised(), 1, leaks=False) == pytest.approx(known(raised()).mean(axis=0), abs=1e-6)
    for strategy in (0, 3):
        model = leaks_of(OfType(NEAR_BASELINE, 1, strategy), 150)
        now, before = (np.abs(read.by_step(first, 1, leaks=False) - known(first)[strategy]).sum()
                       for read in (model, new))
        assert now < 0.3 * before and model._shares()[BLIND].sum(axis=1)[strategy] > 0.8


def test_strong_play_only_says_what_one_of_the_strategies_would_do():
    """Also of someone with a leak."""
    strong = player_types(make_prior()).strong_rules(*kind_of(raised(), 1))
    play = leaks_of(Caller(NEAR_BASELINE, 1), 150).by_step(raised(), 1, leaks=False).T
    assert (play > strong.min(axis=1) - 1e-6).all() and (play < strong.max(axis=1) + 1e-6).all()


def test_strong_play_knows_when_no_raise_is_possible(monkeypatch):
    model, state = LeakModel(make_prior()), PublicState(1)
    assert model.by_step(state, 1, leaks=False)[:, 2].max() > 0.5
    monkeypatch.setattr(PublicState, "can_raise", lambda self, seat: False)
    for leaks in (True, False):
        assert model.by_step(state, 1, leaks)[:, 2].max() == 0


def test_strong_play_answers_a_large_bet_with_fewer_hands_than_a_small_one():
    """Also when one model is asked about both."""
    model, small, large = LeakModel(make_prior()), river(200), river(2000)
    assert kind_of(small, 1)[0] == kind_of(large, 1)[0]
    for leaks in (True, False):
        folds = [model.by_step(bet, 1, leaks)[:, 0].mean() for bet in (small, large)]
        assert folds[0] < folds[1] - 0.1


def test_strong_play_is_followed_with_the_hands_that_strong_players_have():
    model, state = OpponentModel(make_prior()), PublicState(1)
    chances = model.strong_play.chances(state, 1, EVEN, board_table(()))
    expected = model.models["leaks"].by_step(state, 1, leaks=False)[hand_steps(())]
    assert chances == pytest.approx(expected)
    assert chances.shape == (len(EVEN), 3) and chances.sum(axis=1) == pytest.approx(1)


class Passive(OfType):
    """A strong player who checks or calls instead of most of the raises that they should make."""

    def act(self, view, rng):
        action = super().act(view, rng)
        return view.passive if action.kind == "raise" and rng.random() < 0.6 else action


class KnownPassive(Beliefs):
    """What someone expects who knows that player."""

    def chances(self, state, seat, weights, table):
        kind, size = kind_of(state, seat)
        strong = player_types(make_prior()).strong_rules(kind, size, state.can_raise(seat))[:, 0]
        return (leaking(1, 0.4) @ strong).T[hand_steps(state.board)]


def answer_to_a_late_bet(beliefs):
    """How often they fold to a bet on the river, and hold a strong hand if they call, on four boards."""
    answers = []
    for board in ("2c 7d 9h Js 3c", "Ac Kd 8h 8s 4c", "Ts 9s 5h 2d Qc", "6c 6d Jh 3s 7c"):
        hand = Hand(f"5d 4d Kh Qh {board}".split(), 0)
        for action in (Action("raise", 300), CALL, CHECK, Action("raise", 300), CALL,
                       CHECK, Action("raise", 800), CALL, CHECK):
            hand.act(action)
        view, state = hand.view(), PublicState(0)
        for event in view.history:
            state.apply(event)
        table = board_table(view.board)
        chances = beliefs.read(view.history, 0, 0, view.hole).answers(state.after_raise(0, 1500), table)
        folds, calls, _ = chances.sum(axis=0)
        answers.append((folds, chances[table.strength > 0.85, 1].sum() / calls))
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


class OnlyInSmallPots(OfType):
    """Someone with a habit in pots of at most `limit`, who otherwise plays like a strong player."""

    def __init__(self, habit, limit, seed):
        super().__init__(NEAR_BASELINE, seed)
        self.habit, self.limit = habit(NEAR_BASELINE, seed), limit

    def act(self, view, rng):
        small = view.pot + view.to_call <= self.limit
        return self.habit.act(view, rng) if small else super().act(view, rng)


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
    hand = Hand("5d 4d Kh Qh 2c 7d 9h Js 3c".split(), 0)
    for action in (Action("raise", 300), CALL, CHECK, CHECK, CHECK, CHECK, CHECK, Action("raise", 600), CALL):
        hand.act(action)
    record = record_hand(hand, 0)
    model.learn(record)
    keep = math.exp(-1 / model.settings.strong_memory)
    for name in model.models:
        fresh = OpponentModel(make_prior())
        decisions = _scores(fresh.models[name], record)[1]
        assert [state.pot(1) for state, *_ in decisions] == [600, 600, 600, 600, 1800]
        gains = [math.log(chance / (weights @ fresh.strong_play.chances(
            state, 1, weights, board_table(state.board))[:, action]))
            for state, weights, action, chance in decisions]
        found = dict.fromkeys(range(len(POTS) + 1), 0.0)
        found[POTS.index(700)] = sum(gain * keep ** (4 - n) for n, gain in enumerate(gains[:4]))
        found[POTS.index(2000)] = gains[4]
        assert model.by_pot[name] == pytest.approx(list(found.values())), name


def test_strong_play_itself_says_nothing_about_pots():
    """The leak model without a leak plays the same, so nothing speaks for one size of pot or another."""
    model = OpponentModel(make_prior())
    model.models["leaks"].by_step = lambda state, seat, leaks=True, real=model.models["leaks"].by_step: real(state, seat, False)
    for record in hands_against(OfType(NEAR_BASELINE, 1), 30):
        model.learn(record)
    assert model.by_pot["leaks"] == pytest.approx(0, abs=1e-9)


def test_what_was_seen_of_pots_is_mostly_dropped_with_a_wrong_read():
    model = OpponentModel(make_prior())
    model.by_pot["leaks"][:] = 5.0
    model._judge("leaks", np.array([-100.0]))
    assert model.by_pot["leaks"] == pytest.approx(0.5) and model.by_pot["types"] == pytest.approx(0)


def test_the_kind_of_leak_is_told_from_what_follows_from_it():
    passive, caller = (np.mean([leaks_of(player(NEAR_BASELINE, seed), 150, seed).leak(river(600), 1)
                                for seed in range(2)], axis=0) for player in (Passive, Caller))
    assert passive[1, 2] > 0.4 and passive[1, 0] < 0.1  # raises become calls, but folds don't
    assert caller[1, 0] > 0.5 and caller[1, 2] < 0.2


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


def test_a_type_says_something_about_spots_not_seen_yet():
    """Someone who keeps limping in is expected to call more raises too."""
    model, table = TypeModel(make_prior()), board_table(())
    raised = PublicState(0).after_raise(0, 300)
    before = EVEN @ model.chances(raised, 1, EVEN, table)
    hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 1)
    for action in (CALL, CHECK, Action("raise", 200), FOLD):
        hand.act(action)
    record = record_hand(hand, 0)
    for _ in range(12):
        model.learn(record, None)
    after = EVEN @ model.chances(raised, 1, EVEN, table)
    assert after[0] < before[0] - 0.05
    assert model.evidence("preflop bet large") > 1000 * AdaptSettings().evidence_needed


def test_reading_on_equals_reading_at_once():
    model = learned(StyleBot(0.4, 0.8, 0.1, 0.75), 20)
    for beliefs in (model.models["types"], model.models["leaks"], model.models["strength"]):
        for record in hands_against(StyleBot(0.4, 0.8, 0.1, 0.75), 10, seed=5):
            hand = record.button, record.seat, record.hole
            slow = beliefs.read((), *hand)
            for count in range(len(record.history)):
                slow.read(record.history[:count + 1])
            quick = beliefs.read(record.history, *hand)
            assert slow.weights == pytest.approx(quick.weights)
            assert [d[2:] for d in slow.decisions] == [
                (action, pytest.approx(chance)) for _, _, action, chance in quick.decisions]


def test_answers_are_the_hands_times_the_chances():
    model = learned(StyleBot(0.4, 0.8, 0.1, 0.75), 20)
    state, table = PublicState(1), board_table(())
    raised = state.after_raise(0, 300)
    for beliefs in (model.models["types"], model.models["leaks"], model.models["strength"]):
        reader = beliefs.read((), 1, 0, ("As", "Kd"))
        answers = reader.answers(raised, table)
        assert answers.min() >= 0 and answers.sum(axis=1) == pytest.approx(reader.weights)
        assert answers.sum() == pytest.approx(1)
        assert answers[combo_index(("As", "2h"))].sum() == 0  # the bot holds that ace


def test_each_type_answers_with_the_hands_that_it_would_hold():
    """The answers are those of a reader for each type alone, weighed by the types' chances."""
    model = learned(OfType("raises often, but folds to raises", 2), 3).models["types"]
    hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 1)
    for action in [Action("raise", 300), CALL, CHECK, Action("raise", 400)]:
        hand.act(action)
    history = hand.history
    state = PublicState(1)
    for event in history:
        state.apply(event)
    raised, table = state.after_raise(0, 1200), board_table(state.board)
    whole = model.read(history, 1, 0, ("As", "Ah"))
    expected = np.zeros((len(COMBOS), 3))
    for row, chance in enumerate(model.shares):
        alone = copy.deepcopy(model)
        alone._logs = np.where(np.arange(len(model.shares)) == row, 0.0, -np.inf)
        fits = whole._joint[row].sum()  # how well this type explains the hand so far
        expected += chance * fits * alone.read(history, 1, 0, ("As", "Ah")).answers(raised, table)
    answers = whole.answers(raised, table)
    assert answers == pytest.approx(expected)
    same_hands = whole.weights[:, None] * model.chances(raised, 1, whole.weights, table)
    assert abs(answers - same_hands).sum() > 0.01


def test_each_type_keeps_its_hands_from_before_every_decision():
    model = learned(OfType("plays like most, but bets large", 1), 3).models["types"]
    record = next(record for record in hands_against(Fixed(0.0, 0.3), 50)
                  if len(record.history) > 9)
    hand = record.button, record.seat, record.hole
    before, reader = [], model.read((), *hand)
    for count, event in enumerate(record.history):
        if not isinstance(event, BoardDealt) and event.seat != record.seat:
            before.append(reader._rows())
        reader.read(record.history[:count + 1])
    assert len(before) == len(reader.by_type) == len(reader.decisions) > 2
    assert all(kept == pytest.approx(rows) for kept, rows in zip(reader.by_type, before))


def test_what_a_type_expects_changes_with_every_hand():
    model = TypeModel(make_prior())
    state, table = PublicState(1).after_raise(1, 300), board_table(())
    everyone = np.tile(EVEN, (len(model.shares), 1))
    expected = [model.by_type(state, 0, everyone, table)]
    for record in hands_against(Fixed(0.9, 0.0), 12):
        model.learn(record, None)
        expected.append(model.by_type(state, 0, everyone, table))
    folds = [chances[:, :, 0].mean(axis=1) for chances in expected]
    assert (folds[-1][:-1] > folds[0][:-1] + 0.01).all()
    assert folds[-1][-1] > folds[0][-1]  # a leak near the baseline takes longer to find


def test_each_price_gets_its_own_answer():
    """Also when one model is asked about two prices in what counts as the same situation."""
    model, table = TypeModel(make_prior()), board_table(("2c", "7d", "9h", "Js", "3c"))
    state = PublicState(0)
    state.street, state.board = "river", ("2c", "7d", "9h", "Js", "3c")
    state.bets, state.paid = [0, 0], [300, 300]
    small, large = state.after_raise(0, 540), state.after_raise(0, 2100)  # 0.9 and 3.5 pots
    assert small.situation(1) == large.situation(1)
    weights = table.possible / table.possible.sum()
    first = weights @ model.chances(small, 1, weights, table)[:, 0]
    assert weights @ model.chances(large, 1, weights, table)[:, 0] > first + 0.1
    assert weights @ model.chances(small, 1, weights, table)[:, 0] == first


def test_a_leak_of_a_player_near_the_baseline_is_learned():
    prior = make_prior()
    model, state = learned(Fixed(0.75, 0.0), 40).models["types"], PublicState(1).after_raise(1, 300)
    usual = prior.rates(state.situation(0))[0]
    assert model.near_rates(state, 0)[0] > usual + 0.1
    assert TypeModel(prior).near_rates(state, 0)[0] == pytest.approx(usual, abs=0.05)


def test_the_chance_of_each_type_follows_bayes():
    """One hand, worked out again type by type."""
    model = TypeModel(make_prior(), LearningSettings(strong_credit=0))
    hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 1)  # the opponent shows 72
    for action in [Action("raise", 300), CALL, *[CHECK, CHECK] * 3]:
        hand.act(action)
    record = record_hand(hand, 0)
    expected = []
    for row, start in enumerate(model.shares):
        alone = copy.deepcopy(model)
        alone._logs = np.where(np.arange(len(model.shares)) == row, 0.0, -np.inf)
        weights, decisions = follow(alone, record.history, 1, 0, record.hole)
        chance = math.prod(chance for *_, chance in decisions)
        for i, event in enumerate(record.history):
            if isinstance(event, BoardDealt):  # a type that would hold these cards is less likely
                hands, _ = follow(alone, record.history[:i], 1, 0, record.hole)
                chance *= 1 - hands[np.any([HOLDS[card] for card in event.cards], axis=0)].sum()
        expected.append(start * chance * shown_chance(weights, record.shown))
    model.learn(record, None)
    assert model.shares == pytest.approx(np.array(expected) / sum(expected))


def test_the_size_of_a_bet_says_something_about_the_hand_and_the_player():
    """Of two bets at the same spot, the hands behind them differ, and so do the likely types."""
    model, chances = TypeModel(make_prior()), []
    for raise_to in (150, 900):  # a quarter and one and a half of the pot
        hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 1)
        for action in [Action("raise", 300), CALL, CHECK, CHECK, CHECK, CHECK, CHECK,
                       Action("raise", raise_to)]:
            hand.act(action)
        reader = model.read(hand.history, 1, 0, ("As", "Ah"))
        strength = board_table(hand.view().board).strength
        types = reader._joint.sum(axis=1) * model.shares
        chances.append((reader.weights[strength > 0.9].sum(), types / types.sum(),
                        reader.decisions[-1][-1]))
    (small, by_small, chance), (large, by_large, same) = chances
    assert large > small + 0.05 and abs(by_large - by_small).max() > 0.05
    assert chance == same  # the other models foresee no sizes, so they are not compared by it


def test_each_type_judges_the_size_of_a_bet_by_its_own_sizes():
    model = learned(OfType("bets often, but small", 1), 3).models["types"]
    hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 1)
    for action in [Action("raise", 300), CALL, CHECK, Action("raise", 900)]:  # one and a half pots
        hand.act(action)
    before = model.read(hand.history[:-1], 1, 0, ("As", "Ah"))
    state, table = before._state.copy(), board_table(("Kc", "8d", "9h"))
    bets = model.by_type(state, 1, before._rows(), table)[:, :, 2]
    sizes = model.bet_sizes(state, 1)[:, hand_steps(state.board), 3]
    expected = before._joint * bets * sizes
    after = model.read(hand.history, 1, 0, ("As", "Ah"))._joint
    assert after / after.sum() == pytest.approx(expected / expected.sum())
    usual = sizes.mean(axis=1)
    assert usual.max() > 2 * usual.min()  # so it matters whose sizes they are


@pytest.mark.parametrize("before, raise_to, size", [
    ([CHECK], 180, 0), ([CHECK], 360, 1), ([CHECK, Action("raise", 200), Action("raise", 600)], 1100, 0)])
def test_going_all_in_for_little_is_no_sign_of_a_small_bet(before, raise_to, size):
    """Who has no more chips might have bet more, so only smaller bets are ruled out."""
    model, joints = TypeModel(make_prior()), []
    for stack in (300 + raise_to, STACK):
        hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 1, stack)
        for action in [Action("raise", 300), CALL, *before, Action("raise", raise_to)]:
            hand.act(action)
        reader = model.read(hand.history[:-1], 1, 0, ("As", "Ah"), stack)
        joints.append(model.read(hand.history, 1, 0, ("As", "Ah"), stack)._joint)
    state, steps = reader._state, hand_steps(("Kc", "8d", "9h"))
    sizes = model.bet_sizes(state, 1)[:, steps]
    # The chips behind change nothing else, so the two reads differ only by what the size says.
    all_in = joints[0] / sizes[:, :, size:].sum(axis=2)
    chosen = joints[1] / sizes[:, :, size]
    assert all_in / all_in.sum() == pytest.approx(chosen / chosen.sum())
    assert abs(joints[0] - joints[1]).max() > 1e-5


def bets_flop(raise_to, stack=STACK, shown=False):
    """The record of a hand in which the opponent (seat 1) raises, bets the flop and is called or not."""
    hand = Hand("7s 2h As Ah Kc 8d 9h Js 3c".split(), 1, stack)
    for action in [Action("raise", 300), CALL, CHECK, Action("raise", raise_to), CALL if shown else FOLD]:
        hand.act(action)
    while not hand.finished:
        hand.act(CHECK)
    return record_hand(hand, 0)


def flop_state():
    """What the opponent faced in `bets_flop`."""
    hand = Hand("7s 2h As Ah Kc 8d 9h Js 3c".split(), 1)
    for action in [Action("raise", 300), CALL, CHECK]:
        hand.act(action)
    state = PublicState(1)
    for event in hand.history:
        state.apply(event)
    return state


@pytest.mark.parametrize("raise_to, size", [(180, 0), (300, 1), (600, 2), (900, 3)])
def test_the_same_size_again_soon_speaks_for_a_strong_player(raise_to, size):
    """Whatever it is. At first a size may be more usual for some type of weak player."""
    model, state = TypeModel(make_prior()), flop_state()
    for _ in range(12):
        model.learn(bets_flop(raise_to), None)
    chances = model.bet_sizes(state, 1)[..., size].mean(axis=1)
    assert chances[-1] > 0.75 and chances[-1] > chances[:-1].max()


def test_a_player_who_always_uses_one_size_is_followed_for_thousands_of_hands():
    """Some tastes are ruled out for people from the start, and all others look impossible in the end."""
    model, state = TypeModel(make_prior()), flop_state()
    model.learn(bets_flop(300), None)
    for logs in model._tastes.values():
        logs *= 10_000
    sizes = model.bet_sizes(state, 1)
    assert np.isfinite(sizes).all() and sizes.sum(axis=-1) == pytest.approx(np.ones(sizes.shape[:-1]))
    model.learn(bets_flop(300), None)
    assert np.isfinite(model.shares).all()


def test_the_bot_starts_with_the_usual_chances_of_each_taste():
    model = TypeModel(make_prior())
    for state in (flop_state(), river(200), river(2000)):  # a bet, and raises of two sizes of bets
        by_taste = model.types.sizes_by_taste(*kind_of(state, 1))
        expected = np.einsum("tk,tksz->tsz", taste_chances(len(TYPES)), by_taste)
        assert model.bet_sizes(state, 1) == pytest.approx(expected)


def test_a_taste_is_learned_in_each_spot_by_itself_and_fades():
    model, fresh, state = TypeModel(make_prior()), TypeModel(make_prior()), flop_state()
    for _ in range(10):
        model.learn(bets_flop(300), None)
    spot = spot_of(kind_of(state, 1)[0])
    assert all(logs.any() == (spot == here) for here, logs in model._tastes.items())
    river_bet = river()
    assert spot_of(kind_of(river_bet, 1)[0]) != spot
    assert (model.bet_sizes(river_bet, 1) == fresh.bet_sizes(river_bet, 1)).all()
    assert abs(model.bet_sizes(state, 1) - fresh.bet_sizes(state, 1)).max() > 0.3
    learned_so_far = model._tastes[spot].copy()
    model.fade(0.5)
    assert model._tastes[spot] == pytest.approx(0.5 * learned_so_far)
    model.fade(0)
    assert model.bet_sizes(state, 1) == pytest.approx(fresh.bet_sizes(state, 1))


@pytest.mark.parametrize("shown", [True, False])
def test_the_chance_of_each_taste_follows_bayes(shown):
    """By the hands that each type bets with, or by the one that was shown."""
    model, record, state = learned(OfType(TYPES[0], 1), 3).models["types"], bets_flop(900, shown=shown), flop_state()
    spot, before = spot_of(kind_of(state, 1)[0]), copy.deepcopy(model._tastes)
    chances = model.types.sizes_by_taste(*kind_of(state, 1))[..., 3]  # one and a half pots
    if shown:
        assert record.shown is not None
        expected = chances[:, :, hand_steps(state.board)[combo_index(("As", "Ah"))]]
    else:
        reader = model.read(record.history[:-2], 1, 0, record.hole)
        table = board_table(state.board)
        bets = reader._joint * model.by_type(state, 1, reader._rows(), table)[:, :, 2]
        expected = np.einsum("tkh,th->tk", chances[:, :, hand_steps(state.board)],
                             bets / bets.sum(axis=1, keepdims=True))
    model.learn(record, None)
    assert model._tastes[spot] - before[spot] == pytest.approx(np.log(expected), abs=1e-6)


def test_who_goes_all_in_shows_a_taste_for_that_size_or_a_larger_one():
    state, model = flop_state(), TypeModel(make_prior())
    model.learn(bets_flop(180, stack=480), None)
    # Any size was possible for them with more chips, so this says nothing.
    assert abs(model._tastes[spot_of(kind_of(state, 1)[0])]).max() < 1e-6
    model.learn(bets_flop(360, stack=660), None)
    tastes = _softmax(model._tastes[spot_of(kind_of(state, 1)[0])][-1])
    assert tastes[1] < 0.2 * tastes[2:5].min()  # the taste for a single size that is below the all in


def test_the_size_of_a_raise_before_the_flop_says_nothing():
    """It explained no more about real people, so it is left out."""
    model, weights = TypeModel(make_prior()), []
    for raise_to in (200, 900):
        hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 1)
        hand.act(Action("raise", raise_to))
        weights.append(model.read(hand.history, 1, 0, ("As", "Ah"))._joint)
    assert (weights[0] == weights[1]).all()
    hand.act(FOLD)
    model.learn(record_hand(hand, 0), None)
    assert not any(logs.any() for logs in model._tastes.values())


def test_before_the_flop_types_play_the_hands_that_people_like():
    """76 suited is weaker than K4, but people play it as a better hand."""
    model, table = TypeModel(make_prior()), board_table(())
    state = PublicState(1).after_raise(1, 300)
    liked, stronger = combo_index(("7c", "6c")), combo_index(("Kc", "4d"))
    assert table.strength[liked] < table.strength[stronger]
    folds = model.by_type(state, 0, np.tile(EVEN, (len(model.shares), 1)), table)[:-1, :, 0]
    assert (folds[:, liked] < folds[:, stronger]).all()


@pytest.mark.parametrize("raise_to", [300, 1200, STACK])
def test_a_shown_hand_teaches_the_habits_that_play_it_like_that(raise_to):
    """Also after calling all in, where raising was not possible."""
    hand = Hand("As Ah 7c 6c Kc 8d 9h Js 3s".split(), 0)
    for action in [Action("raise", raise_to), CALL, *[CHECK, CHECK] * (3 if raise_to < STACK else 0)]:
        hand.act(action)
    record, model = record_hand(hand, 0), TypeModel(make_prior())
    assert record.shown is not None and set(record.shown) == {"7c", "6c"}
    model.learn(record, None)
    state = PublicState(0).after_raise(0, raise_to)
    kind, size = kind_of(state, 1)
    assert kind == "pre raised" and state.can_raise(1) == (raise_to < STACK)
    assert (size != 0) == (raise_to != 300)
    step = hand_steps(())[combo_index(("7c", "6c"))]
    calls = model.types.rules(kind, size, state.can_raise(1))[1]
    assert model._habits["raised"] == pytest.approx(np.log(calls[:, :, step]), abs=1e-5)
    leaks = model.types.near_rules(kind, size, state.can_raise(1))[1]
    assert model._leaks["raised"] == pytest.approx(np.log(leaks[:, step]), abs=1e-5)


def test_a_hidden_hand_teaches_each_type_by_the_hands_it_would_hold():
    """Who raised first holds other hands on the flop, depending on the type of player."""
    hand = Hand("As Ah 7c 6c Kc 8d 9h Js 3s".split(), 1)
    for action in [Action("raise", 300), CALL, CHECK, Action("raise", 450), FOLD]:
        hand.act(action)
    record, model = record_hand(hand, 0), TypeModel(make_prior())
    assert record.shown is None
    reader = model.read(record.history, 1, 0, record.hole)
    model.learn(record, None)
    (state, *_), weights = reader.decisions[1], reader.by_type[1]
    kind, size = kind_of(state, 1)
    assert len(reader.decisions) == 2 and spot_of(kind) == "leads"
    steps = hand_steps(state.board)
    held = np.array([[row[steps == step].sum() for step in range(STEPS)] for row in weights])
    assert abs(held[-1] - held[0]).max() > 0.005 and abs(held[1] - held[0]).max() > 0.005
    bets, leaks = model.types.rules(kind, size)[2], model.types.near_rules(kind, size)[2]
    for row in range(len(TYPES)):
        assert model._habits["leads"][row] == pytest.approx(np.log(bets[row] @ held[row]), abs=1e-5)
    assert model._leaks["leads"] == pytest.approx(np.log(leaks @ held[-1]), abs=1e-5)


def test_each_hand_counts_a_little_for_a_strong_player():
    """So that being weak has to keep showing: no strong player is quite like the known ones."""
    hand = Hand("As Ah 7c 6c Kc 8d 9h Js 3s".split(), 0)
    for action in [Action("raise", 300), CALL, *[CHECK, CHECK] * 3]:
        hand.act(action)
    record, credit = record_hand(hand, 0), LearningSettings().strong_credit
    model = TypeModel(make_prior())
    explained = model.read(record.history, 0, 0, record.hole).explained(record.shown)
    before = model.shares.copy()
    model.learn(record, None)
    expected = before * explained * np.append(np.ones(len(TYPES)), math.exp(credit))
    assert credit > 0 and model.shares == pytest.approx(expected / expected.sum())


def test_a_player_near_the_baseline_plays_each_street_by_its_own_rates():
    """The types see raises on the flop and turn as one kind of decision, the baseline does not."""
    prior = make_prior()
    prior.table["flop raised large"] = np.array([0.7, 0.2, 0.1])
    prior.table["turn raised large"] = np.array([0.3, 0.6, 0.1])
    model, folds = TypeModel(prior), []
    for street in ("flop", "turn"):
        state = PublicState(1)
        state.street, state.bets, state.paid = street, [0, 0], [300, 300]
        state = state.after_raise(1, 600).after_raise(0, 2400)
        assert state.situation(1) == f"{street} raised large" and kind_of(state, 1)[0] == "raised"
        folds.append(model.near_rates(state, 1)[0])
    assert folds[0] > folds[1] + 0.2


def test_an_unusual_habit_is_learned_within_the_type():
    """Someone who also bets every flop after raising: the type stays, the habit is found."""
    name = "calls nearly everything before the flop"
    model = learned(OfType(name, 3), 60).models["types"]
    assert list(model.likely())[0] == name
    state = PublicState(1)
    state.street, state.board, state.last_raiser = "flop", ("2c", "7d", "9h"), 1
    state.bets, state.paid = [0, 0], [300, 300]
    table = board_table(state.board)
    before = model.by_type(state, 1, np.tile(EVEN, (len(model.shares), 1)), table)
    model._habits["leads"] += 15 * np.log(
        model.types.rules(*kind_of(state, 1))[2].mean(axis=2))  # 15 bets out of 15
    model._cache = {}
    after = model.by_type(state, 1, np.tile(EVEN, (len(model.shares), 1)), table)
    row = TYPES.index(name)
    assert after[row, :, 2].mean() > before[row, :, 2].mean() + 0.12


def test_someone_who_calls_every_bet_is_soon_believed_to():
    """Final test J: the bot bet too little on the turn and river against such people."""
    caller, model = Fixed(0.0, 0.05), TypeModel(make_prior())
    state = PublicState(1)
    state.street, state.board, state.last_raiser = "river", ("2c", "7d", "9h", "Js", "3c"), 0
    state.bets, state.paid = [0, 0], [1000, 1000]
    state, table = state.after_raise(0, 1500), board_table(("2c", "7d", "9h", "Js", "3c"))
    weights, folds = table.possible / table.possible.sum(), []
    for number, record in enumerate(hands_against(caller, 100, me=Fixed(0.0, 0.4))):
        if number in (0, 99):
            folds.append(weights @ model.chances(state, 1, weights, table)[:, 0])
        model.learn(record, None)
    assert folds[0] > 0.4 and folds[1] < 0.1


def test_the_two_parts_of_a_read_make_up_the_whole():
    """What the types and a player near the baseline would do, weighed by their chances."""
    model = learned(OfType("raises often, but folds to raises", 2), 2).models["types"]
    near = float(model.shares[-1])
    assert 0.01 < near < 0.99
    state = PublicState(1)
    for event in (PlayerActed(1, "preflop", Action("raise", 300), 250), PlayerActed(0, "preflop", CALL, 200),
                  BoardDealt("flop", ("Kh", "8d", "3s")), PlayerActed(0, "flop", CHECK, 0),
                  PlayerActed(1, "flop", Action("raise", 400), 400)):
        state.apply(event)
    assert state.to_call(0) == 400
    table = board_table(state.board)
    whole = EVEN @ model.chances(state, 0, EVEN, table)
    typical = EVEN @ model.by_strength(state, 0, table.strength)
    everyone = np.tile(EVEN, (len(model.shares), 1))
    strong = EVEN @ model.by_type(state, 0, everyone, table)[-1]
    assert (1 - near) * typical + near * strong == pytest.approx(whole)
    assert model.by_strength(state, 0, table.strength.reshape(2, -1)).shape == (2, 663, 3)
    # So it matters which of the two it is.
    hands = model.by_strength(state, 0, table.strength) - model.by_type(state, 0, everyone, table)[-1]
    assert abs(hands[table.possible > 0]).max() > 0.1


def test_the_weak_types_can_be_asked_about_when_none_of_them_is_likely():
    model = TypeModel(make_prior())
    state, table = PublicState(1), board_table(())
    before = model.by_strength(state, 1, table.strength)
    model._logs[:-1] -= 2000  # about what a very long session against the baseline gives
    assert model.shares[-1] == 1
    assert model.by_strength(state, 1, table.strength) == pytest.approx(before)


def test_types_are_given_up_when_another_model_predicts_better():
    model = OpponentModel(make_prior())
    model.gains = {"types": 0.5, "leaks": 0.0, "strength": 5.0}
    assert model.best == "strength"
    assert model.trust == pytest.approx(1 - LearningSettings().near_baseline)
    model.over_strong["strength"] = 7.0
    assert model.trust == pytest.approx(1)


def test_the_type_model_follows_a_change_of_style():
    calls, model = "calls nearly everything before the flop", TypeModel(make_prior())
    raised, table = PublicState(1).after_raise(1, 300), board_table(())
    folds = []
    for name in (calls, "folds too much before the flop"):
        for record in hands_against(OfType(name, 1), 60):
            model.learn(record, None)
        folds.append((model.likely()[calls], EVEN @ model.chances(raised, 0, EVEN, table)[:, 0]))
    (before, few), (after, more) = folds
    assert before > 0.6 and after < before / 3 and more > few


def test_the_type_model_forgets_everything_in_the_end():
    model = learned(StyleBot(0.1, 1.1, 0, 0.75), 20).models["types"]
    model.fade(0)
    fresh = TypeModel(make_prior())
    assert model.shares == pytest.approx(fresh.shares) and model.seen == 0
    state, table = PublicState(1), board_table(())
    assert model.chances(state, 1, EVEN, table) == pytest.approx(
        fresh.chances(state, 1, EVEN, table))


@pytest.mark.parametrize("name", ["random", "always-all-in", "always-calls"])
def test_strong_play_never_rules_out_a_legal_action(name):
    """Every action is compared with strong play, so nothing may be impossible for it, whatever hands are left."""
    model = learned(OPPONENTS[name](), 60)
    assert all(np.isfinite(gains).all() and gains.any() for gains in model.by_pot.values())
    for record in hands_against(OPPONENTS[name](), 5, seed=9):
        for state, *_ in follow(model, record.history, record.button, 0, record.hole)[1]:
            chances = model.strong_play.chances(state, 1, None, board_table(state.board))
            assert chances[:, legal_mask(state.situation(1)) == 1].min() > 0.001


@pytest.mark.parametrize("name", ["random", "always-all-in", "always-calls"])
def test_the_type_model_copes_with_any_player(name):
    model = learned(OPPONENTS[name](), 60)
    types = model.models["types"]
    assert np.isfinite(types._logs).all() and all(map(math.isfinite, model.gains.values()))
    for record in hands_against(OPPONENTS[name](), 5, seed=9):
        for state, weights, _, _ in follow(types, record.history, record.button, 0, record.hole)[1]:
            chances = types.chances(state, 1, weights, board_table(state.board))
            assert chances.min() >= -1e-9 and chances.sum(axis=1) == pytest.approx(1)
            assert (chances[:, legal_mask(state.situation(1)) == 0] < 1e-9).all()

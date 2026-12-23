import math
from random import Random

import numpy as np
import pytest

from pokerbot.boards import board_table, combo_index
from pokerbot.cards import COMBOS
from pokerbot.match import play_hand
from pokerbot.opponent_model import (
    LOOSENESS, HabitModel, LearningSettings, OpponentModel, Prior, StrengthModel, follow,
    habit_chances, legal_mask, normalize, shown_chance, style_likelihood, style_means)
from pokerbot.opponents import OPPONENTS, StyleBot
from pokerbot.public import HandRecord, PublicState
from pokerbot.sessions import record_hand
from pokerbot.table import CALL, CHECK, FOLD, STACK, Action, Hand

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


# Habits


def test_rates_start_at_the_prior():
    prior = make_prior()
    for name in [*SITUATIONS, "turn bet large"]:
        assert HabitModel(prior).rates(name) == pytest.approx(prior.rates(name), abs=1e-9)


def test_rates_find_the_true_rates():
    model = OpponentModel(make_prior(), LearningSettings(memory_hands=1e9))
    for record in hands_against(Fixed(0.65, 0.05), 700):
        model.learn(record)
    habits = model.models["habits"]
    assert habits.rates("preflop blind") == pytest.approx([0.65, 0.30, 0.05], abs=0.07)
    assert habits.rates("preflop bet large") == pytest.approx([0.65, 0.30, 0.05], abs=0.08)
    assert model.trust == 1


def test_a_habit_carries_over_to_similar_situations():
    model = HabitModel(make_prior())
    record = HandRecord(0, 1, ("As", "Ah"), (), None)
    state = PublicState(1)
    for _ in range(100):
        model.learn(record, [(state, EVEN, 0, 0.4)])
    assert model.rates("river bet small")[0] > 0.6
    assert 0 < model.evidence("river bet small") < model.evidence("preflop blind") == 100
    assert model.rates("flop free after calling") == pytest.approx(
        make_prior().rates("flop free after calling"))


def test_shown_cards_reveal_whether_raises_need_good_cards():
    def learned(opponent):
        model = OpponentModel(make_prior(up=0.4))
        for record in hands_against(opponent, 100, me=StyleBot(-1, 2, 0, 0)):
            model.learn(record)
        return model.models["habits"].bluff

    any_cards = learned(Fixed(0.0, 0.4))
    good_cards = learned(StyleBot(call_above=-1, raise_above=0.7, bluff=0, size=0.5))
    assert good_cards < 0.45 < 0.6 < any_cards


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


def test_a_player_without_a_leak_earns_little_trust():
    # This player acts exactly at the prior's rates, with cards chosen the prior's way.
    class Usual:
        def new_hand(self):
            self.events = []

        def act(self, view, rng):
            state = PublicState(view.button)
            for event in view.history:
                state.apply(event)
            weights, _ = follow(prior, view.history, view.button, 1 - view.seat, ())
            row = prior.chances(state, view.seat, weights, board_table(view.board))[
                combo_index(view.hole)]
            kind = rng.choices(range(3), row)[0]
            if kind == 2:
                return view.raise_to(3 * max(view.street_bets) or 200)
            return FOLD if kind == 0 else view.passive

    prior = make_prior()
    trusts = []
    for seed in range(3):
        model = OpponentModel(prior)
        for record in hands_against(Usual(), 150, seed=seed):
            model.learn(record)
            trusts.append(model.trust)
    assert np.mean(trusts) < 0.25


def test_old_evidence_fades():
    model = OpponentModel(make_prior(), LearningSettings(memory_hands=10))
    folding, calling = Fixed(0.95, 0.0), Fixed(0.0, 0.0)
    for opponent in (folding, calling):
        for record in hands_against(opponent, 120):
            model.learn(record)
    assert model.models["habits"].rates("preflop blind")[0] < 0.25


def test_a_change_of_style_is_noticed():
    model = OpponentModel(make_prior())
    for record in hands_against(Fixed(0.9, 0.0), 150):
        model.learn(record)
    assert model.trust == 1
    learned = sum(counts.sum() for counts in model.models["habits"].counts.values())
    kept = []
    for record in hands_against(Fixed(0.0, 0.6), 60, seed=2):
        model.learn(record)
        kept.append(sum(counts.sum() for counts in model.models["habits"].counts.values()))
    assert min(kept) < 0.3 * learned  # it threw away most of what it had learned
    # Then it learns the new style.
    for record in hands_against(Fixed(0.0, 0.6), 120, seed=3):
        model.learn(record)
    assert model.models["habits"].rates("preflop blind")[0] < 0.2 and model.trust == 1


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


@pytest.mark.parametrize("better", ["habits", "strength"])
def test_the_model_that_predicts_better_is_used(better):
    model = OpponentModel(make_prior())
    other = {"habits": "strength", "strength": "habits"}[better]
    model.gains = {better: 2.0, other: 1.0}
    assert model.best == better and model.trust == pytest.approx(2 / 3)
    state = PublicState(1)
    table = board_table(())
    assert (model.chances(state, 1, EVEN, table)
            == model.models[better].chances(state, 1, EVEN, table)).all()
    for _ in range(3):
        model.models["strength"].seen["facing a bet"] += 10
    assert model.evidence("preflop blind") == model.models[better].evidence("preflop blind")


def test_each_kind_of_opponent_is_read_by_the_model_that_suits_it():
    strict, blind = OpponentModel(make_prior()), OpponentModel(make_prior())
    for record in hands_against(StyleBot(0.6, 0.9, 0, 0.75), 120):
        strict.learn(record)
    assert strict.best == "strength" and strict.gains["strength"] > strict.gains["habits"]
    for record in hands_against(Fixed(0.2, 0.5), 120):
        blind.learn(record)
    assert blind.gains["habits"] > 0 and blind.trust > 0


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

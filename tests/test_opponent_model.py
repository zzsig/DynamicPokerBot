import copy
import math
from random import Random

import numpy as np
import pytest

from pokerbot.adaptive import AdaptSettings
from pokerbot.boards import HOLDS, board_table, combo_index
from pokerbot.cards import COMBOS
from pokerbot.match import play_hand
from pokerbot.opponent_model import (
    LOOSENESS, HabitModel, LearningSettings, OpponentModel, Prior, StrengthModel, TypeModel,
    _scores, follow, habit_chances, legal_mask, normalize, shown_chance, style_likelihood, style_means)
from pokerbot.opponents import OPPONENTS, StyleBot
from pokerbot.player_types import (
    LEAKS, NEAR_BASELINE, SAMPLES, SPOTS, STEPS, hand_steps, kind_of, player_types, spot_of)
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


@pytest.mark.parametrize("better", ["types", "habits", "strength"])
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
    read = model.read((), 1, 0, ("As", "Ah"))
    assert read.beliefs is model.models[better]


def seen_as_strong(share: float) -> OpponentModel:
    model = OpponentModel(make_prior())
    model.models["types"].seen = 100
    chances = np.append(np.full(len(TYPES), (1 - share) / len(TYPES)), share)
    model.models["types"]._logs = np.log(chances + 1e-12)
    return model


@pytest.mark.parametrize("better", ["habits", "strength"])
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


@pytest.mark.parametrize("other, third", [("habits", "strength"), ("strength", "habits")])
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
    model.over_strong = {"habits": 20.0, "strength": -20.0}
    for name in model.over_strong:
        model._judge(name, np.array([-5.0]))
    assert model.resets == 2 and model.over_strong == {"habits": 0.0, "strength": -20.0}


def test_simple_rules_are_read_better_by_strength_than_by_habits():
    strict, blind = OpponentModel(make_prior()), OpponentModel(make_prior())
    for record in hands_against(StyleBot(0.6, 0.9, 0, 0.75), 120):
        strict.learn(record)
    assert strict.gains["strength"] > strict.gains["habits"]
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


# Types


def learned(opponent, hands, seed=1, prior=None):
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
            led.append(max(model.gains["habits"], model.gains["strength"]))
        assert max(led[50:]) > 5 + LearningSettings().trust_needed, seed  # was enough before
        assert np.mean(trust[50:]) < 0.05 and max(trust[100:]) < 0.05, seed


def test_strong_play_follows_the_strategy_that_the_player_is_like():
    """The first and the last differ most. The others are too alike to tell in 150 hands."""
    state, types = PublicState(1), player_types(make_prior())
    known = types.near_rules(*kind_of(state, 1), state.can_raise(1))[:, ::LEAKS].transpose(1, 2, 0)
    start = TypeModel(make_prior()).without_leaks(state, 1)
    assert start == pytest.approx(known.mean(axis=0), abs=1e-6)
    for strategy, theirs in ((0, known[0]), (3, known[3])):
        for player in (OfType, Caller):
            model = TypeModel(make_prior())
            for record in hands_against(player(NEAR_BASELINE, 1, strategy), 150):
                model.learn(record, None)
            play = model.without_leaks(state, 1)
            # Also of someone with a leak, it only says what one of the strategies would do.
            assert (play > known.min(axis=0) - 1e-6).all()
            assert (play < known.max(axis=0) + 1e-6).all()
            if player is OfType:
                assert np.abs(play - theirs).sum() < 0.1 * np.abs(start - theirs).sum()


def test_strong_play_knows_when_no_raise_is_possible(monkeypatch):
    model, state = TypeModel(make_prior()), PublicState(1)
    assert model.without_leaks(state, 1)[:, 2].max() > 0.5
    monkeypatch.setattr(PublicState, "can_raise", lambda self, seat: False)
    assert model.without_leaks(state, 1)[:, 2].max() == 0


def test_strong_play_answers_a_large_bet_with_fewer_hands_than_a_small_one():
    """Also when one model is asked about both."""
    model, state = TypeModel(make_prior()), PublicState(0)
    state.street, state.board = "river", ("2c", "7d", "9h", "Js", "3c")
    state.bets, state.paid = [0, 0], [600, 600]
    small, large = (state.after_raise(0, bet) for bet in (200, 2000))
    assert kind_of(small, 1)[0] == kind_of(large, 1)[0]
    folds = [model.without_leaks(bet, 1)[:, 0].mean() for bet in (small, large)]
    assert folds[0] < folds[1] - 0.1


def test_strong_play_is_followed_with_the_hands_that_strong_players_have():
    model, state = OpponentModel(make_prior()), PublicState(1)
    table = board_table(())
    chances = model.strong_play.chances(state, 1, EVEN, table)
    assert chances == pytest.approx(model.models["types"].without_leaks(state, 1)[hand_steps(())])
    assert chances.shape == (len(EVEN), 3) and chances.sum(axis=1) == pytest.approx(1)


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
    assert lead > 0 and model.gains == {"types": lead, "habits": 0, "strength": 0}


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
    for beliefs in (model.models["types"], model.models["habits"], model.models["strength"]):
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
    for beliefs in (model.models["types"], model.models["habits"], model.models["strength"]):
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
    sizes = model.types.bet_sizes(*kind_of(state, 1))[:, hand_steps(state.board), 3]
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
    sizes = model.types.bet_sizes(*kind_of(state, 1))[:, steps]
    # The chips behind change nothing else, so the two reads differ only by what the size says.
    all_in = joints[0] / sizes[:, :, size:].sum(axis=2)
    chosen = joints[1] / sizes[:, :, size]
    assert all_in / all_in.sum() == pytest.approx(chosen / chosen.sum())
    assert abs(joints[0] - joints[1]).max() > 1e-5


def test_the_size_of_a_raise_before_the_flop_says_nothing():
    """It explained no more about real people, so it is left out."""
    model, weights = TypeModel(make_prior()), []
    for raise_to in (200, 900):
        hand = Hand("As Ah 7s 2h Kc 8d 9h Js 3c".split(), 1)
        hand.act(Action("raise", raise_to))
        weights.append(model.read(hand.history, 1, 0, ("As", "Ah"))._joint)
    assert (weights[0] == weights[1]).all()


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
    model.gains = {"types": 0.5, "habits": 0.0, "strength": 5.0}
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
def test_the_type_model_copes_with_any_player(name):
    model = learned(OPPONENTS[name](), 60)
    types = model.models["types"]
    assert np.isfinite(types._logs).all() and all(map(math.isfinite, model.gains.values()))
    for record in hands_against(OPPONENTS[name](), 5, seed=9):
        for state, weights, _, _ in follow(types, record.history, record.button, 0, record.hole)[1]:
            chances = types.chances(state, 1, weights, board_table(state.board))
            assert chances.min() >= -1e-9 and chances.sum(axis=1) == pytest.approx(1)
            assert (chances[:, legal_mask(state.situation(1)) == 0] < 1e-9).all()

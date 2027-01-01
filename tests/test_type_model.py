"""The model that recognizes types of player."""

import copy
import math

import numpy as np
import pytest

from pokerbot.adapting.beliefs import LearningSettings, shown_chance, softmax
from pokerbot.adapting.player_types import (
    NEAR_BASELINE, STEPS, hand_steps, kind_of, spot_of, taste_chances,
)
from pokerbot.adapting.rates import legal_mask
from pokerbot.adapting.type_model import TypeModel
from pokerbot.game.boards import HOLDS, board_table, combo_index
from pokerbot.game.cards import COMBOS
from pokerbot.game.public import PublicState, record_hand
from pokerbot.game.table import CALL, CHECK, FOLD, STACK, BoardDealt, PlayerActed
from pokerbot.opponents.scripted import OPPONENTS, StyleBot
from players import (
    EVEN, ON_RIVER, TYPES, Fixed, OfType, OneSize, hands_against, learned, make_prior, play,
    raise_to, raised, river, state_after,
)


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


@pytest.mark.parametrize("share, strategy", [(0.33, 0), (0.5, 1), (0.5, 3), (1.0, 2), (1.5, 3)])
def test_a_strong_player_who_likes_one_size_is_recognized(share, strategy):
    """The bot took Slumbot for a weak player during 10,000 hands, because it nearly always bets half the pot."""
    for seed in range(2):
        model, near = TypeModel(make_prior()), []
        for record in hands_against(OneSize(NEAR_BASELINE, seed, share, strategy), 150, seed):
            model.learn(record, None)
            near.append(model.shares[-1])
        assert min(near[75:]) > 0.9, seed


def test_a_type_says_something_about_spots_not_seen_yet():
    """Someone who keeps limping in is expected to call more raises too."""
    model = TypeModel(make_prior())
    before = EVEN @ model.chances(raised(), 1, EVEN)
    hand = play(CALL, CHECK, raise_to(200), FOLD)
    record = record_hand(hand, 0)
    for _ in range(12):
        model.learn(record, None)
    after = EVEN @ model.chances(raised(), 1, EVEN)
    assert after[0] < before[0] - 0.05


def test_each_type_answers_with_the_hands_that_it_would_hold():
    """The answers are those of a reader for each type alone, weighed by the types' chances."""
    model = learned(OfType("raises often, but folds to raises", 2), 3).models["types"]
    hand = play(raise_to(300), CALL, CHECK, raise_to(400))
    whole = model.read(hand.history, 1, 0, ("As", "Ah"))
    raised = whole.state.after_raise(0, 1200)
    expected = np.zeros((len(COMBOS), 3))
    for row, chance in enumerate(model.shares):
        alone = copy.deepcopy(model)
        alone._logs = np.where(np.arange(len(model.shares)) == row, 0.0, -np.inf)
        fits = whole._joint[row].sum()  # how well this type explains the hand so far
        expected += chance * fits * alone.read(hand.history, 1, 0, ("As", "Ah")).answers(raised)
    answers = whole.answers(raised)
    assert answers == pytest.approx(expected)
    same_hands = whole.weights[:, None] * model.chances(raised, 1, whole.weights)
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
    state = PublicState(1).after_raise(1, 300)
    expected = [model.by_type(state, 0)]
    for record in hands_against(Fixed(0.9, 0.0), 12):
        model.learn(record, None)
        expected.append(model.by_type(state, 0))
    folds = [chances[:, :, 0].mean(axis=1) for chances in expected]
    assert (folds[-1][:-1] > folds[0][:-1] + 0.01).all()
    assert folds[-1][-1] > folds[0][-1]  # a leak near the baseline takes longer to find


def test_each_price_gets_its_own_answer():
    """Also when one model is asked about two prices in what counts as the same situation."""
    model = TypeModel(make_prior())
    small, large = river(540, paid=300), river(2100, paid=300)  # 0.9 and 3.5 pots
    assert small.situation(1) == large.situation(1)
    first, more, again = (ON_RIVER @ model.chances(bet, 1, ON_RIVER)[:, 0] for bet in (small, large, small))
    assert more > first + 0.1 and again == first


def test_a_leak_of_a_player_near_the_baseline_is_learned():
    prior = make_prior()
    model, state = learned(Fixed(0.75, 0.0), 40).models["types"], PublicState(1).after_raise(1, 300)
    usual = prior.rates(state.situation(0))[0]
    assert model.near_rates(state, 0)[0] > usual + 0.1
    assert TypeModel(prior).near_rates(state, 0)[0] == pytest.approx(usual, abs=0.05)


def test_the_chance_of_each_type_follows_bayes():
    """One hand, worked out again type by type."""
    model = TypeModel(make_prior(), LearningSettings(strong_credit=0))
    record = record_hand(play(raise_to(300), CALL, *[CHECK, CHECK] * 3), 0)  # the opponent shows 72
    expected = []
    for row, start in enumerate(model.shares):
        alone = copy.deepcopy(model)
        alone._logs = np.where(np.arange(len(model.shares)) == row, 0.0, -np.inf)
        read = alone.read_record(record)
        chance = math.prod(chance for *_, chance in read.decisions)
        for i, event in enumerate(record.history):
            if isinstance(event, BoardDealt):  # a type that would hold these cards is less likely
                hands = alone.read(record.history[:i], 1, 0, record.hole).weights
                chance *= 1 - hands[np.any([HOLDS[card] for card in event.cards], axis=0)].sum()
        expected.append(start * chance * shown_chance(read.weights, record.shown))
    model.learn(record, None)
    assert model.shares == pytest.approx(np.array(expected) / sum(expected))


def test_the_size_of_a_bet_says_something_about_the_hand_and_the_player():
    """Of two bets at the same spot, the hands behind them differ, and so do the likely types."""
    model, chances = TypeModel(make_prior()), []
    for amount in (150, 900):  # a quarter and one and a half of the pot
        hand = play(raise_to(300), CALL, CHECK, CHECK, CHECK, CHECK, CHECK, raise_to(amount))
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
    hand = play(raise_to(300), CALL, CHECK, raise_to(900))  # one and a half pots
    before = model.read(hand.history[:-1], 1, 0, ("As", "Ah"))
    state = before.state
    bets = model.by_type(state, 1)[:, :, 2]
    sizes = model.bet_sizes(state, 1)[:, hand_steps(state.board), 3]
    expected = before._joint * bets * sizes
    after = model.read(hand.history, 1, 0, ("As", "Ah"))._joint
    assert after / after.sum() == pytest.approx(expected / expected.sum())
    usual = sizes.mean(axis=1)
    assert usual.max() > 2 * usual.min()  # so it matters whose sizes they are


@pytest.mark.parametrize("before, amount, size", [
    ([CHECK], 180, 0), ([CHECK], 360, 1), ([CHECK, raise_to(200), raise_to(600)], 1100, 0)])
def test_going_all_in_for_little_is_no_sign_of_a_small_bet(before, amount, size):
    """Who has no more chips might have bet more, so only smaller bets are ruled out."""
    model, joints = TypeModel(make_prior()), []
    for stack in (300 + amount, STACK):
        hand = play(raise_to(300), CALL, *before, raise_to(amount), stack=stack)
        reader = model.read(hand.history[:-1], 1, 0, ("As", "Ah"), stack)
        joints.append(model.read(hand.history, 1, 0, ("As", "Ah"), stack)._joint)
    state, steps = reader.state, hand_steps(("Kc", "8d", "9h"))
    sizes = model.bet_sizes(state, 1)[:, steps]
    # The chips behind change nothing else, so the two reads differ only by what the size says.
    all_in = joints[0] / sizes[:, :, size:].sum(axis=2)
    chosen = joints[1] / sizes[:, :, size]
    assert all_in / all_in.sum() == pytest.approx(chosen / chosen.sum())
    assert abs(joints[0] - joints[1]).max() > 1e-5


def bets_flop(amount, stack=STACK, shown=False):
    """The record of a hand in which the opponent (seat 1) raises, bets the flop and is called or not."""
    hand = play(raise_to(300), CALL, CHECK, raise_to(amount), CALL if shown else FOLD,
                cards="7s 2h As Ah Kc 8d 9h Js 3c", stack=stack)
    while not hand.finished:
        hand.act(CHECK)
    return record_hand(hand, 0)


def flop_state():
    """What the opponent faced in `bets_flop`."""
    return state_after(play(raise_to(300), CALL, CHECK))


@pytest.mark.parametrize("amount, size", [(180, 0), (300, 1), (600, 2), (900, 3)])
def test_the_same_size_again_soon_speaks_for_a_strong_player(amount, size):
    """Whatever it is. At first a size may be more usual for some type of weak player."""
    model, state = TypeModel(make_prior()), flop_state()
    for _ in range(12):
        model.learn(bets_flop(amount), None)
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
        bets = reader._joint * model.by_type(state, 1)[:, :, 2]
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
    tastes = softmax(model._tastes[spot_of(kind_of(state, 1)[0])][-1])
    assert tastes[1] < 0.2 * tastes[2:5].min()  # the taste for a single size that is below the all in


def test_the_size_of_a_raise_before_the_flop_says_nothing():
    """It explained no more about real people, so it is left out."""
    model, weights = TypeModel(make_prior()), []
    for amount in (200, 900):
        hand = play(raise_to(amount))
        weights.append(model.read(hand.history, 1, 0, ("As", "Ah"))._joint)
    assert (weights[0] == weights[1]).all()
    hand.act(FOLD)
    model.learn(record_hand(hand, 0), None)
    assert not any(logs.any() for logs in model._tastes.values())


def test_before_the_flop_types_play_the_hands_that_people_like():
    """76 suited is weaker than K4, but people play it as a better hand."""
    liked, stronger = combo_index(("7c", "6c")), combo_index(("Kc", "4d"))
    strength = board_table(()).strength
    assert strength[liked] < strength[stronger]
    folds = TypeModel(make_prior()).by_type(PublicState(1).after_raise(1, 300), 0)[:-1, :, 0]
    assert (folds[:, liked] < folds[:, stronger]).all()


@pytest.mark.parametrize("amount", [300, 1200, STACK])
def test_a_shown_hand_teaches_the_habits_that_play_it_like_that(amount):
    """Also after calling all in, where raising was not possible."""
    hand = play(raise_to(amount), CALL, *[CHECK, CHECK] * (3 if amount < STACK else 0),
                cards="As Ah 7c 6c Kc 8d 9h Js 3s", button=0)
    record, model = record_hand(hand, 0), TypeModel(make_prior())
    assert record.shown is not None and set(record.shown) == {"7c", "6c"}
    model.learn(record, None)
    state = PublicState(0).after_raise(0, amount)
    kind, size = kind_of(state, 1)
    assert kind == "pre raised" and state.can_raise(1) == (amount < STACK)
    assert (size != 0) == (amount != 300)
    step = hand_steps(())[combo_index(("7c", "6c"))]
    calls = model.types.rules(kind, size, state.can_raise(1))[1]
    assert model._habits["raised"] == pytest.approx(np.log(calls[:, :, step]), abs=1e-5)
    leaks = model.types.near_rules(kind, size, state.can_raise(1))[1]
    assert model._leaks["raised"] == pytest.approx(np.log(leaks[:, step]), abs=1e-5)


def test_a_hidden_hand_teaches_each_type_by_the_hands_it_would_hold():
    """Who raised first holds other hands on the flop, depending on the type of player."""
    hand = play(raise_to(300), CALL, CHECK, raise_to(450), FOLD, cards="As Ah 7c 6c Kc 8d 9h Js 3s")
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
    hand = play(raise_to(300), CALL, *[CHECK, CHECK] * 3, cards="As Ah 7c 6c Kc 8d 9h Js 3s", button=0)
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
    before = model.by_type(state, 1)
    model._habits["leads"] += 15 * np.log(
        model.types.rules(*kind_of(state, 1))[2].mean(axis=2))  # 15 bets out of 15
    model._cache = {}
    after = model.by_type(state, 1)
    row = TYPES.index(name)
    assert after[row, :, 2].mean() > before[row, :, 2].mean() + 0.12


def test_someone_who_calls_every_bet_is_soon_believed_to():
    """Final test J: the bot bet too little on the turn and river against such people."""
    caller, model = Fixed(0.0, 0.05), TypeModel(make_prior())
    state, folds = river(1500, paid=1000), []
    state.last_raiser = 0
    for number, record in enumerate(hands_against(caller, 100, me=Fixed(0.0, 0.4))):
        if number in (0, 99):
            folds.append(ON_RIVER @ model.chances(state, 1, ON_RIVER)[:, 0])
        model.learn(record, None)
    assert folds[0] > 0.4 and folds[1] < 0.1


def test_the_two_parts_of_a_read_make_up_the_whole():
    """What the types and a player near the baseline would do, weighed by their chances."""
    model = learned(OfType("raises often, but folds to raises", 2), 2).models["types"]
    near = float(model.shares[-1])
    assert 0.01 < near < 0.99
    state = PublicState(1)
    for event in (PlayerActed(1, "preflop", raise_to(300), 250), PlayerActed(0, "preflop", CALL, 200),
                  BoardDealt("flop", ("Kh", "8d", "3s")), PlayerActed(0, "flop", CHECK, 0),
                  PlayerActed(1, "flop", raise_to(400), 400)):
        state.apply(event)
    assert state.to_call(0) == 400
    table = board_table(state.board)
    whole = EVEN @ model.chances(state, 0, EVEN)
    typical = EVEN @ model.by_strength(state, 0, table.strength)
    strong = EVEN @ model.by_type(state, 0)[-1]
    assert (1 - near) * typical + near * strong == pytest.approx(whole)
    assert model.by_strength(state, 0, table.strength.reshape(2, -1)).shape == (2, 663, 3)
    # So it matters which of the two it is.
    hands = model.by_strength(state, 0, table.strength) - model.by_type(state, 0)[-1]
    assert abs(hands[table.possible > 0]).max() > 0.1


def test_the_weak_types_can_be_asked_about_when_none_of_them_is_likely():
    model = TypeModel(make_prior())
    state, strength = PublicState(1), board_table(()).strength
    before = model.by_strength(state, 1, strength)
    model._logs[:-1] -= 2000  # about what a very long session against the baseline gives
    assert model.shares[-1] == 1
    assert model.by_strength(state, 1, strength) == pytest.approx(before)


def test_the_type_model_follows_a_change_of_style():
    calls, model = "calls nearly everything before the flop", TypeModel(make_prior())
    raised, folds = PublicState(1).after_raise(1, 300), []
    for name in (calls, "folds too much before the flop"):
        for record in hands_against(OfType(name, 1), 60):
            model.learn(record, None)
        folds.append((model.likely()[calls], EVEN @ model.chances(raised, 0, EVEN)[:, 0]))
    (before, few), (after, more) = folds
    assert before > 0.6 and after < before / 3 and more > few


def test_the_type_model_forgets_everything_in_the_end():
    model = learned(StyleBot(0.1, 1.1, 0, 0.75), 20).models["types"]
    model.fade(0)
    fresh = TypeModel(make_prior())
    assert model.shares == pytest.approx(fresh.shares) and model.seen == 0
    state = PublicState(1)
    assert model.chances(state, 1, EVEN) == pytest.approx(fresh.chances(state, 1, EVEN))


@pytest.mark.parametrize("name", ["random", "always-all-in", "always-calls"])
def test_the_type_model_copes_with_any_player(name):
    model = learned(OPPONENTS[name](), 60)
    types = model.models["types"]
    assert np.isfinite(types._logs).all() and all(map(math.isfinite, model.gains.values()))
    for record in hands_against(OPPONENTS[name](), 5, seed=9):
        for state, weights, _, _ in types.read_record(record).decisions:
            chances = types.chances(state, 1, weights)
            assert chances.min() >= -1e-9 and chances.sum(axis=1) == pytest.approx(1)
            assert (chances[:, legal_mask(state.situation(1)) == 0] < 1e-9).all()

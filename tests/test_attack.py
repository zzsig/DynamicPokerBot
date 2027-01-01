import math
from dataclasses import replace
from random import Random

import numpy as np
import pytest

from conftest import StubStrategy
from pokerbot.game.cards import COMBOS, DECK
from pokerbot.game.table import CALL, CHECK, FOLD, STACK, Action, Hand
from pokerbot.measuring.attack import Attacker, attack_hand, average_outcomes, measure, view_after


def prepared(strategy, deck, actions, button=0, **options):
    """An attacker in seat 0 and the hand after `actions`."""
    hand = Hand(deck.split(), button)
    for action in actions:
        hand.act(action)
    attacker = Attacker(strategy, **options)
    attacker.new_hand()
    return attacker, hand


def test_beats_a_player_who_always_folds():
    folder = StubStrategy(strong=(1, 0, 0), weak=(1, 0, 0))
    # It wins the big blind on the button and the small blind otherwise.
    assert measure(Attacker(folder), 40)[0].rate == pytest.approx(75)


def test_never_bluffs_a_player_who_never_folds():
    caller = StubStrategy(strong=(0, 1, 0), weak=(0, 1, 0))
    attacker, hand = prepared(caller, "7s 2h As Ad Kc Kd Qh Jh 9c",
                              [CALL, CHECK, CHECK, CHECK, CHECK, CHECK, CHECK])
    assert attacker.act(hand.view(), Random(1)) == CHECK


def test_bets_a_certain_winner():
    caller = StubStrategy(strong=(0, 1, 0), weak=(0, 1, 0))
    attacker, hand = prepared(caller, "As Ks 2d 3h Qs Js Ts 4c 5c", [CALL, CHECK, CHECK])
    raises = [a.raise_to for a in caller.spot(hand.view()).actions if a.kind == "raise"]
    assert attacker.act(hand.view(), Random(1)) == Action("raise", max(raises))


def test_range_follows_the_bots_actions():
    # The bot only ever raises strong hands, so a raise rules out every weak one.
    honest = StubStrategy(strong=(0, 0, 1), weak=(0.5, 0.5, 0))
    attacker, hand = prepared(honest, "Ks Qh As Ad 2c 7d 9h Js 3c", [Action("raise", 300)], 1)
    attacker.act(hand.view(), Random(1))
    possible = {COMBOS[i] for i in np.flatnonzero(attacker.weights)}
    assert possible and all(honest.card_group(combo, ()) for combo in possible)
    assert not any(card in combo for combo in possible for card in ("Ks", "Qh"))


def test_every_action_counts_once(stub_strategy):
    """Following the hand from street to street gives the same as seeing all of it at the end."""
    hand = Hand("Ks Qh As Ad 2c 7d 9h Js 3c".split(), 0)
    following, late = Attacker(stub_strategy), Attacker(stub_strategy)
    following.new_hand()
    late.new_hand()
    for action in (CALL, Action("raise", 300), CALL, CHECK, CHECK, Action("raise", 600), CALL, CHECK):
        hand.act(action)
        if hand.actor == 0:
            following.act(hand.view(), Random(1))
    late.act(hand.view(), Random(1))
    assert hand.street == "river" and following.seen == late.seen == len(hand.history)
    assert len(set(late.weights)) > 2
    assert following.weights == pytest.approx(late.weights)


@pytest.mark.parametrize("button", [0, 1])
@pytest.mark.parametrize("actions", [
    [], [CALL, CHECK], [CALL, CHECK, CHECK, Action("raise", 200)]])
def test_after_a_raise_the_other_player_faces_it(button, actions):
    hand = Hand("Ks Qh As Ad 2c 7d 9h Js 3c".split(), button, 5000)
    for action in actions:
        hand.act(action)
    after = view_after(hand.view(), Action("raise", 700))
    hand.act(Action("raise", 700))
    assert after.to_call > 0 and replace(after, hole=None) == replace(hand.view(), hole=None)


def test_an_impossible_action_is_noticed():
    never_raises = StubStrategy(strong=(0, 1, 0), weak=(0, 1, 0))
    attacker, hand = prepared(never_raises, "Ks Qh As Ad 2c 7d 9h Js 3c",
                              [Action("raise", 300)], 1)
    with pytest.raises(RuntimeError):
        attacker.act(hand.view(), Random(1))


def test_the_bots_cards_are_never_used(stub_strategy):
    results = []
    for bot_cards in ("As Ad", "4c 5d"):
        attacker, hand = prepared(stub_strategy, f"Ks Qh {bot_cards} 2c 7d 9h Js 3c",
                                  [CALL, CHECK, Action("raise", 200)])
        results.append((attacker.act(hand.view(), Random(1)), attacker.weights.tolist()))
    assert results[0] == results[1]


def test_waits_for_its_first_street(stub_strategy):
    attacker, hand = prepared(stub_strategy, "As Ah Ks Kh 2c 7d 9h Js 3c", [],
                              first_street="turn")
    assert attacker.act(hand.view(), Random(1)) == CALL


def test_unknown_sizes_are_added(stub_strategy):
    attacker, hand = prepared(stub_strategy, "As Ah Ks Kh 2c 7d 9h Js 3c", [],
                              unknown_sizes=True)
    known, extra = Attacker(stub_strategy)._raises(hand.view()), attacker._raises(hand.view())
    assert set(known) < set(extra) and Action("raise", STACK) in extra
    assert len(extra) == len(set(extra))


def test_averaging_over_the_bots_hands_does_not_change_the_average(stub_strategy):
    """Scoring with every possible hand must agree with scoring the cards actually dealt."""
    differences = []
    for index in range(1500):
        rng = Random(index)
        hand = Hand.deal(rng, index % 2)
        attacker = Attacker(stub_strategy)
        attacker.new_hand()
        while not hand.finished:
            view, board = hand.view(), hand.board
            if hand.actor == 1:
                hand.act(stub_strategy.decide(view).pick(rng))
            else:
                # Cheap fixed play: this test is about the scoring, not the choices.
                hand.act(rng.choice([view.passive, view.passive, view.raise_to(3 * view.pot)
                                     if view.can_raise else view.passive]))
        if hand.folded is None:
            differences.append(attacker.expected_showdown(hand, 0, board, rng) - hand.winnings()[0])
    n = len(differences)
    spread = np.std(differences) / math.sqrt(n)
    assert n > 300 and abs(np.mean(differences)) < 3.5 * spread


def test_same_seed_same_result(stub_strategy):
    attacker = Attacker(stub_strategy)
    assert attack_hand(attacker, 1, 0) == attack_hand(attacker, 1, 0)
    assert measure(attacker, 8, seed=2) == measure(attacker, 8, seed=2, workers=2)


def test_attacks_the_real_format(toy):
    from conftest import toy_bucket
    from pokerbot.strategies.strategy import GtoStrategy

    strategy = GtoStrategy(toy[0], bucket=toy_bucket)
    for index in range(6):
        assert abs(attack_hand(Attacker(strategy), 1, index)) <= STACK


def test_folds_a_weak_hand_to_a_raise_only_strong_hands_make():
    honest = StubStrategy(strong=(0, 0, 1), weak=(1, 0, 0))
    attacker, hand = prepared(honest, "7s 2h As Ad 2c 7d 9h Js 3c", [Action("raise", 300)], 1)
    assert attacker.act(hand.view(), Random(1)) == FOLD


def test_finds_a_planted_weakness():
    """Never folding is a big weakness, so it must cost clearly more than a plainer mix."""
    plain = StubStrategy(strong=(0, 0.8, 0.2), weak=(1, 0, 0))
    never_folds = StubStrategy(strong=(0, 0.8, 0.2), weak=(0, 1, 0))
    before, after = [measure(Attacker(bot), 120)[0] for bot in (plain, never_folds)]
    assert after.rate - after.margin > before.rate + before.margin


def test_early_all_ins_are_scored_on_new_boards():
    """Boards that happened to favour an all-in must not also be the ones that score it."""
    caller = StubStrategy(strong=(0, 1, 0), weak=(0, 1, 0))
    caller.spot = lambda view, spot=caller.spot: _all_in_only(spot(view))
    scores, truths = [], []
    for index in range(200):
        rng = Random(index)
        # Q3 wins about half the time, so the attacker's sampled boards decide whether it goes all in.
        hand = Hand([*"Qh 3d 2c 2d".split(), *rng.sample(
            [card for card in DECK if card not in ("Qh", "3d", "2c", "2d")], 5)], 0)
        attacker = Attacker(caller)
        attacker.new_hand()
        action = attacker.act(hand.view(), rng)
        if action.kind != "raise":
            continue
        for step in (action, CALL):
            hand.act(step)
        scores.append(attacker.expected_showdown(hand, 0, (), rng) / STACK)
        truth = average_outcomes(("Qh", "3d"), (), attacker.weights > 0, Random(-index - 1))
        truths.append(truth @ attacker.weights / attacker.weights.sum())
    assert len(scores) > 50
    gap = np.array(scores) - np.array(truths)
    assert abs(gap.mean()) < 3.5 * gap.std() / math.sqrt(len(gap))


def _all_in_only(spot):
    if not spot.view.can_raise:
        return spot
    return replace(spot, actions=(*spot.actions[:2], Action("raise", spot.view.max_raise_to)))


def test_a_shorter_stack_limits_what_can_be_won(stub_strategy):
    folder = StubStrategy(strong=(1, 0, 0), weak=(1, 0, 0))
    # All but the attacker's own small blind is won when the bot folds to an all-in.
    assert measure(Attacker(folder), 40, stack=600)[0].rate == pytest.approx(75)
    caller = StubStrategy(strong=(0, 1, 0), weak=(0, 1, 0))
    _, pairs = measure(Attacker(caller), 40, stack=600)
    assert 0 < max(map(abs, pairs)) <= 600


def test_a_showdown_is_read_with_the_real_stack():
    """The strategy must be asked about the stack that was played, also after the last action."""
    asked = []

    class Asked(StubStrategy):
        def spot(self, view):
            asked.append(view.stack)
            return super().spot(view)

    strategy = Asked(strong=(0, 1, 0), weak=(0, 1, 0))
    attacker, hand = prepared(strategy, "As Ah 7c 2d Kd Qs 9h 4c 3s", [])
    hand = Hand("As Ah 7c 2d Kd Qs 9h 4c 3s".split(), 0, 600)
    hand.act(Action("raise", 600))
    hand.act(CALL)
    attacker.expected_showdown(hand, 0, (), Random(1))
    assert asked and set(asked) == {600}

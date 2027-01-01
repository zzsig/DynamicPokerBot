from random import Random

import numpy as np
import pytest

from pokerbot.game.cards import DECK, compare
from pokerbot.game.table import BIG_BLIND, SMALL_BLIND
from pokerbot.strategies import pushfold
from pokerbot.strategies.pushfold import CLASS_INDEX, make_table, solve


def chance(rows, name):
    return float(rows[CLASS_INDEX[name]])


def test_every_pair_of_hands_is_counted_once():
    ways, result = pushfold._tables()
    assert ways.sum() == 1326 * 1225 and (ways == ways.T).all()
    # Aces against aces can be dealt in 6 ways, and against ace-king suited in 6 x 4 less 12.
    assert ways[CLASS_INDEX["AA"], CLASS_INDEX["AA"]] == 6
    assert ways[CLASS_INDEX["AA"], CLASS_INDEX["AKs"]] == 12
    assert np.abs(result + result.T).max() < 1e-4  # what one wins the other loses


@pytest.mark.parametrize("mine, theirs", [
    ("As Ah", "Kd Kc"), ("7c 2d", "As Ks"), ("Jh Ts", "2c 2d"), ("Ad 5c", "Ah 9s")])
def test_the_table_agrees_with_dealing_the_cards(mine, theirs):
    a, b = tuple(mine.split()), tuple(theirs.split())
    rng, rest = Random(4), [card for card in DECK if card not in a + b]
    won = np.mean([compare(a, b, tuple(rng.sample(rest, 5))) for _ in range(20_000)])
    i, j = (CLASS_INDEX[pushfold.preflop_class(hand)] for hand in (a, b))
    # The table averages over suits, which moves a result by up to about 0.03.
    assert pushfold._tables()[1][i, j] == pytest.approx(won, abs=0.05)


def test_a_small_table_can_be_made_again():
    made = make_table(boards=640, seed=5, workers=1).astype(float) / pushfold.SCALE
    kept = np.load(pushfold.TABLE) / pushfold.SCALE
    assert made.shape == kept.shape == (169, 169)
    assert np.abs(made - kept).mean() < 0.02
    assert np.corrcoef(made.ravel(), kept.ravel())[0, 1] > 0.98


def shortfall(stack):
    """How many chips more per hand both players together could win by playing perfectly against the
    solution."""
    ways, result = pushfold._tables()
    push, call = solve(stack)
    small, big = min(SMALL_BLIND, stack), min(BIG_BLIND, stack)
    showdown = ways * result * stack
    button = np.maximum(ways @ (1 - call) * big + showdown @ call, -small * ways.sum(axis=1))
    blind = showdown @ push
    if stack > BIG_BLIND:
        blind = np.maximum(blind, -big * (ways @ push))
    return (button.sum() + blind.sum() + small * (ways @ (1 - push)).sum()) / ways.sum()


@pytest.mark.parametrize("stack", [1, 51, 100, 101, 250, 800, 1500, 2500])
def test_solutions_are_close_to_exact(stack):
    """Both players together could win less than a hundredth of a big blind per 100 hands more."""
    assert 0 <= shortfall(stack) + 1e-9 < 0.01


def test_strong_hands_go_in_and_weak_ones_fold_more_as_stacks_grow():
    shares = []
    for stack in (300, 600, 1000, 2000):
        push, call = solve(stack)
        for name in ("AA", "KK", "AKs"):
            assert chance(push, name) > 0.99 and chance(call, name) > 0.99
        shares.append((push.mean(), call.mean()))
    assert all(a > b for one, two in zip(shares, shares[1:]) for a, b in zip(one, two))
    push, call = solve(1000)
    assert chance(push, "72o") < 0.01 and chance(call, "72o") < 0.01
    assert push.mean() > call.mean()  # going all in can win without a showdown


def test_known_limits_of_all_in_or_fold():
    """With 32o, all in wins 32.3% against any two cards, so it loses 0.354 stacks. That is less
    than the 50 chips a fold costs up to a stack of 141, as long as everything is called."""
    assert (solve(141)[1] > 0.99).all()
    assert chance(solve(136)[0], "32o") > 0.9 and chance(solve(146)[0], "32o") < 0.1
    assert chance(solve(2000)[0], "22") > 0.9 and chance(solve(2000)[0], "A2o") > 0.9


@pytest.mark.parametrize("stack", [60, 100])
def test_a_big_blind_who_is_all_in_always_calls(stack):
    assert (solve(stack)[1] == 1).all()

from random import Random

import pytest

from conftest import PREFLOP_GROUPS, make_strategy_data, toy_bucket
from pokerbot import baseline
from pokerbot.strategy import VERY_STRONG, Decision, GtoStrategy, rule_action
from pokerbot.table import CALL, CHECK, FOLD, STACK, Action, Hand


def raise_to(amount):
    return Action("raise", amount)


def view_after(actions, hole="As Ah", button=0, board="2c 7d 9h Js 3c"):
    """The view of the player to act, who holds `hole`."""
    other = "4c 5h"
    probe = Hand([*other.split(), *hole.split(), *board.split()], button)
    for action in actions:
        probe.act(action)
    if probe.actor == 1:
        return probe.view()
    hand = Hand([*hole.split(), *other.split(), *board.split()], button)
    for action in actions:
        hand.act(action)
    return hand.view()


# The rule used when the strategy has nothing stored.

SHOVE = [raise_to(STACK)]


@pytest.mark.parametrize("strength, expected", [
    (0.85, CALL), (0.66, CALL), (0.60, FOLD), (0.35, FOLD)])
def test_rule_against_an_all_in_on_the_first_bet(strength, expected):
    view = view_after(SHOVE)
    assert rule_action(view, (FOLD, CALL), strength) == expected


def test_rule_calls_lighter_at_a_better_price():
    small = view_after([CALL, CHECK, raise_to(100)])
    big = view_after([CALL, CHECK, raise_to(1000)])
    assert rule_action(small, (FOLD, CALL), 0.45) == CALL
    assert rule_action(big, (FOLD, CALL), 0.45) == FOLD


def test_rule_checks_when_free_and_bets_strong_hands():
    view = view_after([CALL, CHECK])
    menu = (CHECK, raise_to(100), raise_to(200), raise_to(400))
    assert rule_action(view, menu, 0.1) == CHECK
    assert rule_action(view, menu, 0.9) == raise_to(200)  # the pot is 200


# Reading the stored strategy, on a tiny one in the real format.

@pytest.fixture(scope="module", params=["nearest", "uniform"])
def strategy(request, toy):
    return GtoStrategy(toy[0], request.param, bucket=toy_bucket)


def test_every_situation_gets_a_legal_answer(strategy, toy):
    sources = set()
    for view in toy[2]:
        decision = strategy.decide(view)
        sources.add(decision.source)
        assert sum(decision.probabilities) == pytest.approx(1, abs=1e-5)
        assert min(decision.probabilities) >= 0
        for action in decision.actions:
            hand = replay(view)
            hand.act(action)  # raises an error if the action is not legal
    if strategy.gaps == "uniform":
        assert sources == {"exact", "uniform"}
    else:
        assert "exact" in sources and "neighbour" in sources and "uniform" not in sources


def replay(view):
    spare = [card for card in ("2h", "2d", "2s", "3h", "3d", "3s", "4h", "4d", "4s", "5s", "5d")
             if card not in view.hole + view.board]
    rival, board = spare[:2], [*view.board, *spare[2:7 - len(view.board)]]
    holes = [*view.hole, *rival] if view.seat == 0 else [*rival, *view.hole]
    hand = Hand([*holes, *board], view.button)
    for event in view.history:
        if hasattr(event, "action"):
            hand.act(event.action)
    return hand


def test_all_hands_at_once_match_one_at_a_time(strategy, toy):
    from dataclasses import replace

    from pokerbot.cards import COMBOS

    for view in toy[2][::60]:
        actions, table = strategy.decide_all(view)
        assert table.shape == (1326, len(actions))
        for i in range(0, 1326, 97):
            if set(COMBOS[i]) & set(view.board):
                assert not table[i].any()
            else:
                decision = strategy.decide(replace(view, hole=COMBOS[i]))
                assert decision.actions == actions
                assert tuple(table[i]) == decision.probabilities


def test_answers_match_the_original_rows(strategy, toy):
    from src.blueprint.abstraction import information_key

    _, rows, views = toy
    checked = {"exact": 0, "other": 0}
    for view in views:
        spot = strategy.spot(view)
        group = strategy.card_group(view.hole, view.board)
        observation, cards = strategy._cards(spot, group)
        key = information_key(observation, spot.menu, schema=baseline.SCHEMA, equity_cards=cards)
        row = rows.get(key)
        learned = row is not None and row[3] and min(row[2]) != max(row[2])
        decision = strategy.decide(view)
        if learned:
            assert decision.source == "exact"
            assert decision.probabilities == pytest.approx(row[2], abs=1e-6)
        else:
            assert decision.source != "exact"
        checked["exact" if learned else "other"] += 1
    assert min(checked.values()) > 20


def test_known_group_and_actual_cards_give_the_same_key(toy):
    """Asking about a card group must be the same as holding those cards."""
    from src.blueprint.abstraction import information_key

    strategy = GtoStrategy(toy[0], bucket=toy_bucket)

    class RealTable:
        bucket = staticmethod(toy_bucket)

    seen = set()
    for view in toy[2]:
        spot = strategy.spot(view)
        observation, cards = strategy._cards(spot, strategy.card_group(view.hole, view.board))
        keys = {information_key(o, spot.menu, schema=baseline.SCHEMA, equity_cards=c)
                for o, c in ((spot.observation, RealTable), (observation, cards))}
        assert len(keys) == 1
        seen.add((view.street, view.seat == view.button))
    assert len(seen) == 8  # four streets, both positions


def test_neighbours_are_close_and_sorted(toy):
    strategy = GtoStrategy(toy[0], bucket=toy_bucket)
    assert strategy._neighbours["river"][25][:2] in ([24, 26], [26, 24])
    assert 25 not in strategy._neighbours["river"][25]
    assert max(abs(g - 25) for g in strategy._neighbours["river"][25]) <= 8
    assert set(strategy._neighbours["preflop"]) == set(PREFLOP_GROUPS)


def test_aces_never_fold_to_an_all_in_without_a_row(toy):
    decision = GtoStrategy(toy[0], bucket=toy_bucket).decide(view_after(SHOVE))
    assert decision.source == "rule" and decision.probability(CALL) == 1
    weak = GtoStrategy(toy[0], bucket=toy_bucket).decide(view_after(SHOVE, hole="7s 2d"))
    assert weak.probability(FOLD) == 1


OPEN_500, OPEN_1500 = [raise_to(500)], [raise_to(1500)]  # the strategy has no open to 1500


def strategy_facing_500(tmp_path, chances, gaps="nearest", visits=5000, **options):
    """A strategy that only knows an open to 500.

    `chances` maps hands to chances of folding, or to None for a row that never learned.
    """
    from src.blueprint.abstraction import information_key

    one_row = [["0" * 32, ["check", "min"], [0.4, 0.6], 1.0, 1]]
    reader = GtoStrategy(make_strategy_data(tmp_path / "first", one_row), bucket=toy_bucket)
    spot = reader.spot(view_after(OPEN_500))
    rows = []
    for group, fold in chances.items():
        observation, cards = reader._cards(spot, group)
        names = [choice.name for choice in spot.menu]
        if fold is None:
            fold = 1 / len(names)
            rest = fold
        else:
            rest = (1 - fold) / (len(names) - 1)
        rows.append([information_key(observation, spot.menu, schema=baseline.SCHEMA,
                                     equity_cards=cards),
                     names, [fold] + [rest] * (len(names) - 1), 5.0, visits])
    return GtoStrategy(make_strategy_data(tmp_path / "second", rows), gaps,
                       bucket=toy_bucket, **options)


@pytest.mark.parametrize("gaps", ["nearest", "uniform"])
def test_an_unknown_size_is_translated_to_the_closest_known_one(project_code, tmp_path, gaps):
    strategy = strategy_facing_500(tmp_path, {"QJs": 0.4}, gaps)
    known = strategy.decide(view_after(OPEN_500, "Qd Jd"))
    unknown = strategy.decide(view_after(OPEN_1500, "Qd Jd"))
    assert (known.source, unknown.source) == ("exact", "translated")
    assert unknown.probabilities == known.probabilities
    assert unknown.probability(FOLD) == pytest.approx(0.4)
    assert min(a.raise_to for a in unknown.actions if a.kind == "raise") == 2900


def test_translation_skips_rows_that_never_learned(project_code, tmp_path):
    chances = {"QJs": None}
    nearest = strategy_facing_500(tmp_path / "a", chances, "nearest")
    uniform = strategy_facing_500(tmp_path / "b", chances, "uniform")
    view = view_after(OPEN_1500, "Qd Jd")
    assert nearest.decide(view).source == "rule"
    assert uniform.decide(view).source == "translated"


def test_a_similar_hand_can_be_found_at_a_similar_size(project_code, tmp_path):
    strategy = strategy_facing_500(tmp_path, {"KQo": 0.3}, "nearest")
    assert "KQo" in strategy._neighbours["preflop"]["QJs"][:6]
    decision = strategy.decide(view_after(OPEN_1500, "Qd Jd"))
    assert decision.source == "neighbour"
    assert decision.probability(FOLD) == pytest.approx(0.3)


def raised(decision):
    return sum(p for a, p in zip(decision.actions, decision.probabilities) if a.kind == "raise")


@pytest.mark.parametrize("thin_raises, visits, hand, calls", [
    ("call", 2999, "QJs", True), ("call", 3000, "QJs", False), ("call", 0, "AA", True),
    ("strong", 2999, "QJs", True), ("strong", 3000, "QJs", False), ("strong", 0, "AA", False),
    ("keep", 0, "QJs", False)])
def test_raises_in_thinly_trained_spots(project_code, tmp_path, thin_raises, visits, hand, calls):
    strategy = strategy_facing_500(tmp_path, {hand: 0.4}, visits=visits, thin_raises=thin_raises)
    hole = {"QJs": "Qd Jd", "AA": "As Ah"}[hand]
    # The same must hold for the exact row and for one borrowed from a similar size.
    for size, source in ((OPEN_500, "exact"), (OPEN_1500, "translated")):
        decision = strategy.decide(view_after(size, hole))
        assert decision.source == ("called" if calls else source)
        assert decision.probability(FOLD) == pytest.approx(0.4)
        assert decision.probability(CALL) == pytest.approx(0.6 if calls else 0.1)
        assert raised(decision) == pytest.approx(0 if calls else 0.5)


def test_a_row_borrowed_from_a_similar_hand_follows_the_same_rule(project_code, tmp_path):
    for thin_raises, source in (("keep", "neighbour"), ("strong", "called"), ("call", "called")):
        strategy = strategy_facing_500(tmp_path / thin_raises, {"KQo": 0.3}, visits=10,
                                       thin_raises=thin_raises)
        for size in (OPEN_500, OPEN_1500):
            assert strategy.decide(view_after(size, "Qd Jd")).source == source


@pytest.mark.parametrize("thin_raises", ["strong", "call"])
def test_only_raises_over_a_bet_change(toy, thin_raises):
    plain = GtoStrategy(toy[0], bucket=toy_bucket)
    limited = GtoStrategy(toy[0], thin_raises=thin_raises, bucket=toy_bucket)
    called = kept = 0
    for view in toy[2]:
        before, after = plain.decide(view), limited.decide(view)
        very_strong = plain._strength[view.street][
            plain.card_group(view.hole, view.board)] >= VERY_STRONG[view.street]
        if view.to_call and before.source != "rule" and (
                thin_raises == "call" or not very_strong):
            assert after.source == "called" and raised(after) == 0
            assert after.probability(FOLD) == before.probability(FOLD)
            called += 1
        else:
            assert after == before
            kept += bool(view.to_call)
    assert called > 20 and kept > 0


def test_unknown_bet_sizes_use_a_similar_known_size(toy):
    strategy = GtoStrategy(toy[0], bucket=toy_bucket)
    sources = {}
    for hole in ("As Ks", "Qs Jd", "9s 8d", "6s 6d", "Ks 3d"):
        view = view_after([raise_to(260)], hole)
        assert view.to_call == 160  # the real price is what counts, not the similar size's
        decision = strategy.decide(view)
        sources[decision.source] = sources.get(decision.source, 0) + 1
        assert all(a.kind != "raise" or a.raise_to >= view.min_raise_to for a in decision.actions)
    assert set(sources) <= {"translated", "neighbour", "exact"}


def test_decision_probability_and_pick():
    decision = Decision((FOLD, CALL), (0.25, 0.75), "exact")
    assert decision.probability(CALL) == 0.75 and decision.probability(CHECK) == 0
    picks = [decision.pick(Random(i)) for i in range(4000)]
    assert picks.count(CALL) / 4000 == pytest.approx(0.75, abs=0.03)


def test_clear_errors(tmp_path, toy):
    with pytest.raises(ValueError, match="gaps"):
        GtoStrategy(toy[0], "random")
    with pytest.raises(ValueError, match="thin_raises"):
        GtoStrategy(toy[0], thin_raises="never")
    with pytest.raises(FileNotFoundError, match="pokerbot.baseline"):
        GtoStrategy(tmp_path)


# The full downloaded strategy.

@pytest.fixture(scope="module")
def full(full_strategy_data):
    return GtoStrategy(full_strategy_data)


def test_full_strategy_size(full):
    assert len(full.rows) == baseline.ENTRIES
    assert full.rows.find("0" * 32) is None


def test_full_strategy_plays_the_first_bet_sensibly(full):
    aces, trash = full.decide(view_after([])), full.decide(view_after([], hole="7s 2d"))
    assert aces.source == trash.source == "exact"
    assert aces.probability(FOLD) < 0.01 and trash.probability(FOLD) > 0.9


def test_full_strategy_against_an_all_in_on_the_first_bet(full):
    for hole, action in (("As Ah", CALL), ("Ks Kd", CALL), ("7s 2d", FOLD), ("Jh 8d", FOLD)):
        assert full.decide(view_after(SHOVE, hole)).probability(action) == 1

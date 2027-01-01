"""The solver for one exact turn or river situation."""

from itertools import combinations
from random import Random

import numpy as np
import pytest

from pokerbot.game.boards import board_table, combo_index
from pokerbot.game.cards import COMBOS, DECK, compare
from pokerbot.game.table import CALL, CHECK, FOLD, STACK, Action, Hand
from pokerbot.solving.betting import (
    ACTS, CALL_MOVE, FOLDED, FOLD_MOVE, RIVER_COMES, SHOWDOWN, BotSizes, Sizes, build,
)
from pokerbot.solving.solver import Habits, Solution

RIVER = ("As", "Kd", "7c", "7h", "2s")
TURN = RIVER[:4]
CHECK_ONLY = Sizes((), (), 0, all_in_from=0)  # all in stays possible
ONE_BET = Sizes((1.0,), (), 1)
MANY = Sizes((0.33, 0.75, 1.5), (1.0,), 3)


def only(*hands):
    """A range of exactly these hands, given as (cards, weight)."""
    result = np.zeros(len(COMBOS))
    for cards, weight in hands:
        result[number(cards)] = weight
    return result


def number(cards):
    return combo_index((cards[:2], cards[2:]))


def some_ranges(seed=1):
    return np.random.default_rng(seed).random((2, len(COMBOS)))


def small_ranges(board):
    """25 possible hands for each player."""
    rng, ranges = np.random.default_rng(3), np.zeros((2, len(COMBOS)))
    free = [i for i, hole in enumerate(COMBOS) if not set(hole) & set(board)]
    for row in ranges:
        row[rng.choice(free, 25, replace=False)] = rng.random(25)
    return ranges


def always(column, moves):
    """A strategy that makes the same move with every hand."""
    return np.eye(moves)[[column] * len(COMBOS)]


# The betting.

@pytest.mark.parametrize("seed", range(40))
def test_the_betting_follows_the_rules_of_the_table(seed):
    rng = Random(seed)
    level, button = rng.choice([100, 350, 1500, 4000, 9000]), rng.randrange(2)
    hand = Hand.deal(rng, button)
    if level > 100:
        hand.act(Action("raise", level))
    hand.act(CALL)
    if level == 100:
        hand.act(CHECK)
    while hand.street != "turn":
        hand.act(CHECK)
    # Small sizes too, so that the smallest legal raise matters.
    sizes = rng.choice([MANY, Sizes((0.1, 1.0), (0.05, 0.5), 5)])
    node = build(level, 1 - button, sizes, sizes)
    while not hand.finished:
        if node.kind == RIVER_COMES:
            node = node.river
        view = hand.view()
        assert (node.kind, node.player, node.put_in) == (ACTS, view.seat, view.contributed)
        assert (FOLD_MOVE in node.moves) == bool(view.to_call)
        raises = [move for move in node.moves if move > 0]
        if view.can_raise:
            assert max(raises) == view.max_raise_to and min(raises) >= view.min_raise_to
        else:
            assert not raises
        move = rng.choice(node.moves)
        hand.act(FOLD if move == FOLD_MOVE else view.passive if move == CALL_MOVE
                 else Action("raise", move))
        node = node.children[node.moves.index(move)]
    if hand.folded is not None:
        assert (node.kind, node.player) == (FOLDED, hand.folded)
    else:
        assert node.kind == SHOWDOWN
    assert min(node.put_in) == min(hand.contributed)


def test_sizes_are_shares_of_the_pot_and_big_ones_become_all_in():
    root = build(1000, 0, Sizes((0.5, 1.0, 3.5), (1.0,), 2))
    assert root.moves == (CALL_MOVE, 1000, 2000, 9000)  # 3.5 pots is 7,000 of 9,000 left
    after_bet = root.children[1]
    assert after_bet.moves == (FOLD_MOVE, CALL_MOVE, 1000 + 4000, 9000)
    assert after_bet.children[2].moves == (FOLD_MOVE, CALL_MOVE, 9000)  # no raises left


def test_small_bets_are_moved_up_to_the_smallest_legal_one():
    root = build(100, 0, Sizes((0.1,), (0.1,), 2))
    assert root.moves[1] == 100
    assert root.children[1].moves[2] == 200


def test_a_reraise_is_at_least_as_big_as_the_last_raise():
    root = build(1000, 0, Sizes((1.0,), (0.01,), 3))
    after_bet = root.children[1]  # a bet of 2,000
    assert after_bet.moves[2] == 4000
    assert after_bet.children[2].moves[2] == 6000


def test_all_in_is_left_out_when_it_is_many_pots():
    sizes = Sizes((1.0,), (1.0,), 2, all_in_until=4)
    root = build(1000, 0, sizes)  # 9,000 into 2,000 is 4.5 pots
    assert root.moves == (CALL_MOVE, 2000)
    assert root.children[1].moves == (FOLD_MOVE, CALL_MOVE, 9000)  # 7,000 more into 6,000
    # Only the chips above the other player's bet count: 7,900 into 4,200 after a bet of 1,100.
    sizes = Sizes((0.55,), (), 1, all_in_until=1.9)
    after_bet = build(1000, 0, sizes).children[1]
    assert after_bet.moves == (FOLD_MOVE, CALL_MOVE, 9000)
    sizes = Sizes((1.0,), (1.0,), 2, all_in_until=4)
    assert build(1200, 0, sizes).moves == (CALL_MOVE, 2400, 8800)


def test_only_the_bot_gets_its_own_sizes():
    few, river = Sizes((0.5,), (), 1, all_in_until=1), Sizes((1.0,), (), 1, all_in_until=1)
    later = BotSizes(0, Sizes((2.0,), (), 1, all_in_until=1))
    root = build(1000, 1, few, river, bot=BotSizes(0, Sizes((0.5, 3.0), (), 2), later))
    assert root.moves == (CALL_MOVE, 1000)  # seat 1 acts first
    checked, bet = root.children
    assert checked.player == 0 and checked.moves == (CALL_MOVE, 1000, 6000, 9000)  # and all in
    assert bet.moves == (FOLD_MOVE, CALL_MOVE, 9000)  # may raise all in, unlike seat 1
    assert checked.children[1].moves == (FOLD_MOVE, CALL_MOVE)
    after = checked.children[0].river
    assert after.moves == (CALL_MOVE, 2000)
    assert after.children[0].moves == (CALL_MOVE, 4000)


@pytest.mark.parametrize("all_in_from, raised_to", [(0.67, 5000), (0.5, 9000)])
def test_the_bots_other_limits_are_its_own_too(all_in_from, raised_to):
    few = Sizes((0.5,), (), 1, all_in_until=1)
    more = Sizes((), (1.0,), 2, all_in_from=all_in_from, all_in_until=1)
    root = build(1000, 1, few, few, bot=BotSizes(0, more, BotSizes(0, few)))
    raised = root.children[root.moves.index(1000)]  # the one bet that `few` allows
    assert raised.moves == (FOLD_MOVE, CALL_MOVE, raised_to)


def test_extra_bets_are_added_only_where_asked():
    root = build(1000, 0, ONE_BET, extra={(CALL_MOVE,): (700,)})
    assert root.moves == (CALL_MOVE, 2000, 9000)
    assert root.children[0].moves == (CALL_MOVE, 700, 2000, 9000)


# The results.

def brute_force(board, mine, theirs):
    """The average result of one range against another when nobody bets."""
    total = weight = 0.0
    for i in np.flatnonzero(mine):
        for j in np.flatnonzero(theirs):
            if set(COMBOS[i]) & set(COMBOS[j]):
                continue
            rest = [c for c in DECK if c not in {*COMBOS[i], *COMBOS[j], *board}]
            runs = list(combinations(rest, 5 - len(board)))
            result = sum(compare(COMBOS[i], COMBOS[j], (*board, *run)) for run in runs)
            total += mine[i] * theirs[j] * result / len(runs)
            weight += mine[i] * theirs[j]
    return total / weight


@pytest.mark.parametrize("board", [TURN, RIVER])
def test_showdowns_match_comparing_every_pair_of_hands(board):
    ranges = small_ranges(board)
    if len(board) == 5:  # check
        root, locks = build(500, 0, CHECK_ONLY), {(): always(0, 2), (CALL_MOVE,): always(0, 2)}
    else:  # nothing can be bet on the river if all is in, so go all in and call
        root = build(500, 0, CHECK_ONLY, CHECK_ONLY)
        locks = {(): always(1, 2), (9500,): always(1, 2)}
    solution = Solution(board, root, ranges, 1, locks=locks, keep_rivers=True)
    amount = 500 if len(board) == 5 else STACK
    expected = amount * brute_force(board, *ranges)
    assert solution.value(0) == pytest.approx(expected, abs=0.01 * amount)
    assert solution.value(1) == pytest.approx(-expected, abs=0.01 * amount)


def test_checking_to_the_end_from_the_turn_matches_comparing_every_pair_of_hands():
    ranges = small_ranges(TURN)
    # No bets exist at all, so the river always comes.
    never = Sizes((), (), 0, all_in_until=0)
    solution = Solution(TURN, build(500, 0, never, never), ranges, 1, keep_rivers=True)
    expected = 500 * brute_force(TURN, *ranges)
    assert solution.value(0) == pytest.approx(expected, abs=5)
    assert solution.value(1) == pytest.approx(-expected, abs=5)


def test_a_fold_wins_what_the_other_player_put_in_with_every_hand():
    ranges = small_ranges(RIVER)
    sizes = Sizes((1.0,), (), 1, all_in_until=0)
    root = build(500, 0, sizes)
    locks = {(): always(1, 2), (1000,): always(0, 2)}  # bet, then fold
    solution = Solution(RIVER, root, ranges, 1, locks=locks)
    cards = [set(combo) for combo in COMBOS]
    values, theirs = solution._hand_values(0, best=False), solution._ranges[1]
    # The other player's likeliest hands, because one's own hand must be left out only once.
    for column in np.argsort(theirs)[-5:]:
        mine = cards[solution._cards.combos[column]]
        possible = sum(float(share) for share, i in zip(theirs, solution._cards.combos)
                       if not mine & cards[i])
        assert values[column] == pytest.approx(500 * possible, rel=1e-3)
    assert solution.value(0) == pytest.approx(500, rel=1e-3)


def test_bluffs_and_calls_have_the_known_right_frequencies():
    # Seat 0 has the best hand or nothing, and seat 1 a hand in between. All in is 9,000 into a
    # pot of 2,000, so seat 1 calls 2 / 11 of the time and 9 / 20 of the bets are bluffs.
    board = ("Ah", "Kh", "8c", "5d", "2s")
    ranges = [only(("AcAd", 1), ("JcTd", 1)), only(("KcQd", 1))]
    solution = Solution(board, build(1000, 0, CHECK_ONLY), ranges, 3000)
    first = solution.strategy(())
    assert first[number("AcAd"), 1] == pytest.approx(1, abs=0.01)
    assert first[number("JcTd"), 1] == pytest.approx(9 / 11, abs=0.02)
    reply = solution.strategy((9000,))
    assert reply[number("KcQd"), 1] == pytest.approx(2 / 11, abs=0.02)
    assert solution.value(0) == pytest.approx(1000 * 9 / 11, abs=15)


@pytest.mark.parametrize("level", [300, 3000])
def test_more_rounds_leave_less_to_gain_on_the_river(level):
    root = build(level, 0, MANY)
    gains = [Solution(RIVER, root, some_ranges(), rounds).gain() / (2 * level)
             for rounds in (30, 300)]
    assert 0 <= gains[1] < 0.01 < gains[0]


def test_the_turn_solution_leaves_little_to_gain():
    root = build(2000, 1, ONE_BET, ONE_BET)
    few, many = (Solution(TURN, root, some_ranges(), rounds, 12, keep_rivers=True)
                 for rounds in (20, 160))
    assert 0 <= many.gain() / 4000 < 0.02 < few.gain() / 4000
    assert many.value(0) == pytest.approx(-many.value(1), abs=1)


def test_the_strategy_is_a_probability_for_each_move_and_repeats_exactly():
    root = build(2000, 0, ONE_BET, ONE_BET)
    first, second = (Solution(TURN, root, some_ranges(), 12) for _ in range(2))
    for path in ((), (CALL_MOVE,), (4000,)):
        table = first.strategy(path)
        possible = np.array([not set(hole) & set(TURN) for hole in COMBOS])
        assert table[possible].sum(axis=1) == pytest.approx(1)
        assert not table[~possible].any()
        assert (table >= 0).all()
        assert (table == second.strategy(path)).all()


def test_a_fixed_strategy_stays_fixed_and_the_other_player_uses_it():
    root = build(1000, 0, ONE_BET)
    free = Solution(RIVER, root, some_ranges(), 300)
    never_fold = always(1, 3)
    path = (2000,)
    assert root.children[1].moves == (FOLD_MOVE, CALL_MOVE, 9000)
    fixed = Solution(RIVER, root, some_ranges(), 300, locks={path: never_fold})
    assert (fixed.strategy(path) == never_fold).all()
    assert fixed.value(0) > free.value(0) + 20
    weak = number("4c3d")  # nothing to bluff for any more
    assert fixed.strategy(())[weak, 1] < 0.02


# Players with habits.

def tends_to(call, share):
    """A player who checks and, in this share of their play, always calls or always folds."""
    def ask(node, before, chances, strength):
        habit = np.zeros_like(chances)
        habit[node.moves.index(CALL_MOVE if call else FOLD_MOVE) if FOLD_MOVE in node.moves
              else 0] = 1
        return share, habit
    return ask


@pytest.mark.parametrize(("share", "calls"), [(0.1, 2 / 11), (0.5, 0.5)])
def test_the_free_part_of_a_player_makes_up_for_their_habits(share, calls):
    # As above, seat 1 should call 2 / 11 of the time. With a habit of calling less often than
    # that, the free part still gets there. With one of calling more often, it can only fold.
    ranges = [only(("AcAd", 1), ("JcTd", 1)), only(("KcQd", 1))]
    situation = ("Ah", "Kh", "8c", "5d", "2s"), build(1000, 0, CHECK_ONLY), ranges, 3000
    habits = Solution(*situation).habits(1, tends_to(True, share))
    solution = Solution(*situation, habits=habits)
    assert solution.strategy((9000,))[number("KcQd"), 1] == pytest.approx(calls, abs=0.02)
    bluffs = solution.strategy(())[number("JcTd"), 1]
    assert bluffs == pytest.approx(9 / 11 if share == 0.1 else 0, abs=0.02)


@pytest.mark.parametrize("board", [TURN, RIVER])
def test_habits_followed_always_are_a_fixed_strategy(board):
    rivers = ONE_BET if len(board) == 4 else None
    situation = board, build(1000, 0, ONE_BET, rivers), some_ranges(), 40
    always_calls = tends_to(True, 1.0)
    habits = Solution(*situation, keep_rivers=True).habits(1, always_calls)
    solution = Solution(*situation, keep_rivers=True, habits=habits)
    for path in ((CALL_MOVE,), (2000,), (9000,)):
        table = solution.strategy(path)[[number("4c3d"), number("AcAd")]]
        assert table[:, solution.node(path).moves.index(CALL_MOVE)] == pytest.approx(1)


def test_the_bot_makes_the_most_of_habits_on_the_river_to_come():
    # Seat 1 always checks and calls. So seat 0 checks the turn, sees the river card, and then
    # goes all in with every hand that is ahead.
    mine, theirs = (only(*((c, 1) for c in cards)) for cards in (("QcQd", "9h8h"), ("JhTh", "QsJc")))
    situation = TURN, build(500, 0, CHECK_ONLY, CHECK_ONLY), [mine, theirs], 200, 48
    habits = Solution(*situation, keep_rivers=True).habits(1, tends_to(True, 1.0))
    solution = Solution(*situation, keep_rivers=True, habits=habits)
    total = pairs = 0
    for i in np.flatnonzero(mine):
        rest = [c for c in DECK if c not in {*COMBOS[i], *TURN}]
        for card in rest:
            against = [j for j in np.flatnonzero(theirs)
                       if not set(COMBOS[j]) & {*COMBOS[i], card}]
            ahead = sum(compare(COMBOS[i], COMBOS[j], (*TURN, card)) for j in against)
            total += max(STACK * ahead, 500 * ahead) / 44
        pairs += sum(not set(COMBOS[j]) & set(COMBOS[i]) for j in np.flatnonzero(theirs))
    assert total / pairs > 3000
    assert solution.value(0) == pytest.approx(total / pairs, rel=0.01)


def test_a_player_plans_for_their_own_later_habits():
    # Seat 0 has the best hand. After a check, seat 1 always goes all in, but then seat 0 folds
    # 42% of the time by habit: 0.42 * -1,000 + 0.58 * 10,000 = 5,380. Going all in is called half
    # of the time by habit, and otherwise folded to: 0.5 * 10,000 + 0.5 * 1,000 = 5,500.
    ranges = [only(("AcAd", 1)), only(("KcQd", 1))]
    situation = ("Ah", "Kh", "8c", "5d", "2s"), build(1000, 0, CHECK_ONLY), ranges, 2000
    habit_of = {(): (0, 0), (CALL_MOVE, 9000): (0.42, 0), (CALL_MOVE,): (1, 1), (9000,): (0.5, 1)}

    def ask(node, before, chances, strength):
        share, move = habit_of[node.path]
        habit = np.zeros_like(chances)
        habit[move] = 1
        return share, habit

    first, second = (Solution(*situation).habits(player, ask) for player in (0, 1))
    solution = Solution(*situation, habits=Habits(
        first.shares + second.shares, first.table + second.table, None))
    assert solution.strategy(())[number("AcAd"), 1] == pytest.approx(1, abs=0.02)
    assert solution.value(0) == pytest.approx(5500, abs=50)


def test_every_river_card_has_its_own_habits():
    # Seat 0 can only win by bluffing the river. Seat 1 folds on spades and calls on the rest.
    ranges = [only(("4c3d", 1)), only(("AcAd", 1))]
    situation = TURN, build(500, 0, CHECK_ONLY, CHECK_ONLY), ranges, 200, 48
    rivers = [card for card in DECK if card not in TURN]

    def ask(node, before, chances, strength):
        habit = np.zeros_like(chances)
        habit[node.moves.index(CALL_MOVE)] = 1
        if before is not None and FOLD_MOVE in node.moves:
            spades = [card[1] == "s" for card in rivers]
            habit[:, spades] = 0
            habit[node.moves.index(FOLD_MOVE), spades] = 1
        return 1.0, habit

    habits = Solution(*situation, keep_rivers=True).habits(1, ask)
    solution = Solution(*situation, keep_rivers=True, habits=habits)
    # 12 of the 44 cards that can come are spades.
    assert solution.value(0) == pytest.approx(500 * (12 - 32) / 44, abs=15)


@pytest.mark.parametrize("followed", ["turn", "river"])
def test_habits_of_one_street_leave_the_other_free(followed):
    # Seat 1 folds to every bet on one street. On the other one they never fold their best hands.
    situation = TURN, build(1000, 0, ONE_BET, ONE_BET), some_ranges(), 40
    folds = {"turn": [], "river": []}

    def ask(node, before, chances, strength):
        street = "river" if before else "turn"
        if node.path in ((2000,), (9000,)) and before in (None, (CALL_MOVE, CALL_MOVE)):
            folds[street].append(chances[node.moves.index(FOLD_MOVE)])
        return tends_to(False, float(street == followed))(node, before, chances, strength)

    habits = Solution(*situation, keep_rivers=True).habits(1, ask)
    folds = {"turn": [], "river": []}
    Solution(*situation, keep_rivers=True, habits=habits).habits(1, ask)
    for street, chances in folds.items():
        assert len(chances) == 2
        assert [table.min() for table in chances] == pytest.approx(
            [float(street == followed)] * 2, abs=0.01)


def test_no_habits_change_nothing():
    situation = TURN, build(2000, 0, ONE_BET, ONE_BET), some_ranges(), 12
    plain = Solution(*situation, keep_rivers=True)
    same = Solution(*situation, habits=plain.habits(0, tends_to(True, 0.0)))
    assert (plain.strategy(()) == same.strategy(())).all()


def test_habits_are_asked_for_with_each_hands_play_and_strength():
    asked = []

    def ask(node, before, chances, strength):
        asked.append((before, node.path))
        assert chances.shape == (len(node.moves), *strength.shape)
        assert chances.sum(axis=0) == pytest.approx(1)
        if before is None:
            assert chances == pytest.approx(solution.strategy(node.path)[cards.combos].T, abs=1e-6)
            assert strength[place("AcAd")] > 0.98 > 0.1 > strength[place("4c3d")]
        else:
            river = DECK.index("2s") - sum(DECK.index(c) < DECK.index("2s") for c in TURN)
            column = list(cards.combos[cards.river_index[river]]).index(number("AcAd"))
            assert strength.shape == (48, 1081)
            assert strength[river, column] == board_table((*TURN, "2s")).strength[number("AcAd")]
        return 0.5, chances

    solution = Solution(TURN, build(1000, 0, ONE_BET, ONE_BET), some_ranges(), 12,
                        keep_rivers=True)
    cards = solution._cards

    def place(hand):
        return list(cards.combos).index(number(hand))

    solution.habits(0, ask)
    assert (None, ()) in asked and (None, (CALL_MOVE,)) not in asked  # only the player's own
    assert ((CALL_MOVE, CALL_MOVE), ()) in asked  # the river after two checks


def test_habits_that_lose_part_of_a_hand_are_refused():
    solution = Solution(RIVER, build(1000, 0, ONE_BET), some_ranges(), 5)
    with pytest.raises(ValueError, match="add up to 1"):
        solution.habits(0, lambda node, before, chances, strength: (0.5, 0.9 * chances))


def test_habits_of_another_situation_are_refused():
    situation = RIVER, build(1000, 0, ONE_BET), some_ranges(), 5
    habits = Solution(*situation).habits(0, tends_to(True, 0.5))
    with pytest.raises(ValueError, match="another situation"):
        Solution(RIVER, build(1000, 0, MANY), some_ranges(), 5, habits=habits)
    with pytest.raises(ValueError, match="keep_rivers"):
        Solution(TURN, build(1000, 0, ONE_BET, ONE_BET), some_ranges(), 1).habits(0, None)


def test_what_cannot_be_solved_is_refused():
    root = build(1000, 0, ONE_BET)
    with pytest.raises(ValueError, match="turn and the river"):
        Solution(RIVER[:3], root, some_ranges(), 1)
    with pytest.raises(ValueError, match="no possible hand"):
        Solution(RIVER, root, [only(("AsAc", 1)), some_ranges()[0]], 1)
    with pytest.raises(ValueError, match="wrong shape"):
        Solution(RIVER, root, some_ranges(), 1, locks={(): np.zeros((5, 3))})
    with pytest.raises(ValueError, match="no card to come"):
        Solution(RIVER, build(1000, 0, ONE_BET, ONE_BET), some_ranges(), 1)
    with pytest.raises(ValueError, match="needs the river.s"):
        Solution(TURN, root, some_ranges(), 1)
    with pytest.raises(ValueError, match="keep_rivers"):
        Solution(TURN, build(1000, 0, ONE_BET, ONE_BET), some_ranges(), 1).gain()


@pytest.mark.parametrize("board", [TURN, RIVER])
def test_numbers_out_of_range_are_not_played(board):
    ranges = some_ranges()
    ranges[0, number("QcJc")] = np.inf
    rivers = ONE_BET if len(board) == 4 else None
    with np.errstate(invalid="ignore"), pytest.raises(FloatingPointError, match="out of range"):
        Solution(board, build(1000, 0, ONE_BET, rivers), ranges, 5)

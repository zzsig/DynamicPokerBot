from collections import Counter
from itertools import combinations
from random import Random

import pytest

from pokerbot.game.cards import DECK, compare, strength
from pokerbot.game.table import CALL, CHECK, FOLD, STACK, Action, Hand
from pokerbot.measuring.match import average_all_in, play_deal, play_hand, play_match, summarize
from pokerbot.opponents.scripted import OPPONENTS, AllInBot, StyleBot
from pokerbot.shared import parallel
from pokerbot.shared.parallel import run_parallel
from pokerbot.strategies.bot import GtoBot


class Folder:
    def new_hand(self):
        pass

    def act(self, view, rng):
        return FOLD if view.to_call else CHECK


class Watcher(Folder):
    """Folds, and remembers every deal it saw."""

    def __init__(self):
        self.seen = []

    def act(self, view, rng):
        self.seen.append((view.hole, view.seat == view.button))
        return super().act(view, rng)


def test_summary_of_known_numbers():
    result = summarize([100.0, -100.0, 300.0, 100.0], hands_per_sample=2)
    assert result.rate == 100 and result.hands == 8
    assert result.margin == pytest.approx(1.96 * 163.299 / 2, rel=1e-3)
    assert "+100.0" in str(result)


def test_always_folding_first_loses_the_blinds():
    result = play_match(Folder(), AllInBot(), 50).result
    assert result.rate == -75 and result.margin == 0


def test_identical_players_come_out_exactly_even():
    result = play_match(AllInBot(), AllInBot(), 30).result
    assert result.rate == 0 and result.margin == 0


def test_both_sides_of_a_deal_are_played():
    bot, opponent = Watcher(), Watcher()
    play_deal(bot, opponent, seed=1, index=0)
    # Only the button acts in these hands, and both players get the button's cards once.
    assert len(bot.seen) == len(opponent.seen) == 1
    assert bot.seen == opponent.seen


def test_same_seed_same_result_with_any_number_of_workers(stub_strategy):
    opponent = OPPONENTS["maniac"]()
    first = play_match(GtoBot(stub_strategy), opponent, 40, seed=3)
    assert first == play_match(GtoBot(stub_strategy), opponent, 40, seed=3, workers=2)
    assert first != play_match(GtoBot(stub_strategy), opponent, 40, seed=4)


def test_changing_one_player_does_not_change_the_deals(stub_strategy):
    deals = []
    for opponent in OPPONENTS.values():
        bot = Watcher()
        for index in range(5):
            play_deal(bot, opponent(), seed=1, index=index)
        deals.append([hole for hole, on_button in bot.seen if on_button])
    assert all(deal == deals[0] for deal in deals)


def test_all_in_average_is_close_to_the_true_chance():
    deck = "As Ah Ks Kh 2c 7d 9h Js 3c".split()
    hand = Hand(deck, 0)
    hand.act(Action("raise", STACK))
    hand.act(CALL)
    values = [average_all_in(hand, (), Random(i)) / STACK for i in range(20)]
    # Aces beat kings about 82% of the time, so they win about 0.64 of a stack on average.
    assert sum(values) / 20 == pytest.approx(0.64, abs=0.03)


@pytest.mark.parametrize("board, wins, boards", [
    # Kings beat aces only with one of the two kings left, and here no other card matters.
    ("2c 7d 9h Js", 42, 44), ("2c 7d 9h", None, 990)])
def test_all_ins_with_few_cards_to_come_are_exact(board, wins, boards):
    board = tuple(board.split())
    hand = Hand([*"As Ah Ks Kh".split(), *board, *"3c 4c".split()[:5 - len(board)]], 0)
    hand.act(Action("raise", STACK))
    hand.act(CALL)
    rest = [card for card in DECK if card not in hand.holes[0] + hand.holes[1] + board]
    runouts = list(combinations(rest, 5 - len(board)))
    results = [compare(*hand.holes, board + runout) for runout in runouts]
    assert len(results) == boards and (wins is None or results.count(1) == wins)
    exact = sum(results) / boards * STACK
    assert average_all_in(hand, board, Random(1)) == average_all_in(hand, board, Random(2))
    assert average_all_in(hand, board, Random(1)) == pytest.approx(exact)


def test_no_averaging_when_the_betting_ends_on_the_river():
    hand = Hand("As Ah Ks Kh 2c 7d 9h Js Kc".split(), 0)
    caller = StyleBot(call_above=-1, raise_above=2, bluff=0, size=0)
    assert play_hand(hand, (caller, caller), [Random(1), Random(2)]) == -100


def test_run_parallel_keeps_the_order():
    assert run_parallel(lambda i: i * i, 50, 3) == [i * i for i in range(50)]


def test_run_parallel_works_where_processes_cannot_fork(monkeypatch):
    monkeypatch.setattr(parallel, "get_all_start_methods", lambda: ["spawn"])
    monkeypatch.setattr(parallel, "get_context", None)
    assert run_parallel(lambda i: i * i, 5, 3) == [0, 1, 4, 9, 16]


def test_sources_are_counted(stub_strategy):
    sources = play_match(GtoBot(stub_strategy), OPPONENTS["always-calls"](), 20, workers=2).sources
    assert isinstance(sources, Counter) and set(s for _, s in sources) == {"exact"}
    assert sources["preflop", "exact"] >= 40


@pytest.mark.parametrize("name", OPPONENTS)
def test_opponents_play_complete_legal_hands(name):
    rng = Random(2)
    for number in range(150):
        hand = Hand.deal(rng, number % 2)
        play_hand(hand, (OPPONENTS[name](), OPPONENTS["random"]()), (rng, rng))
        assert hand.finished and sum(hand.winnings()) == 0


def test_opponents_have_the_habits_they_are_named_for():
    def folds(name):
        rng, bot, count = Random(5), OPPONENTS[name](), 0
        for number in range(300):
            hand = Hand.deal(rng, 0)
            hand.act(Action("raise", 300))
            count += bot.act(hand.view(), rng) == FOLD
        return count / 300

    assert folds("always-calls") == 0
    assert folds("calls-too-much") < folds("tight-aggressive") < folds("folds-too-much")


def test_betting_bot_bets_often_and_gives_up_to_raises():
    rng, bot = Random(6), OPPONENTS["bets-often"]()
    bets = folds = 0
    for _ in range(400):
        hand = Hand.deal(rng, 0)
        hand.act(CALL)
        hand.act(CHECK)
        bets += bot.act(hand.view(), rng).kind == "raise"
        hand.act(Action("raise", 200))
        hand.act(Action("raise", 800))
        folds += bot.act(hand.view(), rng) == FOLD
    assert 0.6 < bets / 400 < 0.8 and folds / 400 > 0.6


def test_betting_bot_never_folds_for_free():
    rng, bot = Random(8), OPPONENTS["bets-often"]()
    for number in range(300):
        hand = Hand.deal(rng, 0)
        if number % 2:  # it checks behind or bets; otherwise it calls the blind or raises
            hand.act(CALL)
        assert bot.act(hand.view(), rng) != FOLD


def test_style_bot_wants_more_for_a_higher_price():
    bot = StyleBot(call_above=0.5, raise_above=2, bluff=0, size=0)
    answers = []
    for amount in (200, STACK):
        hand = Hand("2c 3c Js 9d 2d 7d 9h Jc 3s".split(), 0)  # J9 has a strength of about 0.65
        hand.act(Action("raise", amount))
        answers.append(bot.act(hand.view(), Random(1)))
    assert answers == [CALL, FOLD]


def test_strength():
    assert strength(("As", "Ah"), ()) > strength(("9s", "8s"), ()) > strength(("7s", "2h"), ())
    assert strength(("As", "Ks"), ("Qs", "Js", "Ts")) == 1
    on_board = ("As", "Ks", "Qs", "Js", "Ts")
    assert strength(("2h", "3d"), on_board) == 0.5  # everyone ties

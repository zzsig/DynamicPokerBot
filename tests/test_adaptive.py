import copy
from random import Random

import numpy as np
import pytest

from pokerbot import adaptive
from pokerbot.adaptive import AdaptiveBot, AdaptSettings, action_values, shift
from pokerbot.match import play_hand
from pokerbot.opponent_model import Beliefs, HandReader, OpponentModel
from pokerbot.opponents import OPPONENTS, GtoBot
from pokerbot.public import HandRecord, PublicState
from pokerbot.sessions import record_hand
from pokerbot.strategy import Decision
from pokerbot.table import CALL, CHECK, FOLD, STACK, Action, Hand
from test_opponent_model import Caller, Fixed, OnlyInSmallPots, learned, make_prior

SETTINGS = AdaptSettings()
MIX = np.array([0.3, 0.5, 0.2])
PLENTY = np.full(3, 1e6)
SURE = np.ones(3)


class Rates(Beliefs):
    """Beliefs that every hand acts at the same rates."""

    def __init__(self, fold, call, up):
        self.row = np.array([fold, call, up], dtype=float)

    def chances(self, state, seat, weights, table):
        row = (self.row + 1e-9) * [state.to_call(seat) > 0, 1, state.can_raise(seat)]
        return np.tile(row / row.sum(), (len(weights), 1))


def river_view(mine="7s 2h"):
    """Seat 0 is first to act on the river, with 600 in the pot."""
    hand = Hand(f"{mine} Ks Kh As Qd 9h Js 3c".split(), 1)
    hand.act(Action("raise", 300))
    hand.act(CALL)
    for _ in range(2):
        hand.act(CHECK)
        hand.act(CHECK)
    return hand.view()


def trained(strategy, opponent, hands=120):
    bot = AdaptiveBot.fresh(strategy, make_prior())
    play_against(bot, opponent, hands)
    return bot


def play_against(bot, opponent, hands, seed="train"):
    actions = []
    for number in range(hands):
        rng = Random(f"{seed}-{number}")
        hand = Hand.deal(rng, number % 2)
        play_hand(hand, (bot, opponent), (rng, rng))
        actions += [str(e) for e in hand.history]
        if hasattr(bot, "hand_over"):
            bot.hand_over(record_hand(hand, 0))
    return actions


# What each action is worth


def test_a_bluff_earns_what_the_folds_are_worth():
    view = river_view()
    bluff = Action("raise", 600)
    values = action_values(view, (CHECK, bluff), Rates(0.6, 0.4, 0)).chips
    ahead = values[0] / 300  # checking plays for the 300 that each player has put in
    assert -1 < ahead < -0.7
    # The bluff wins 300 with a fold, and plays for 900 with a call.
    assert values[1] == pytest.approx(0.6 * 300 + 0.4 * 900 * ahead)


def test_folding_costs_what_was_put_in():
    hand = Hand("7s 2h Ks Kh As Qd 9h Js 3c".split(), 1)
    hand.act(Action("raise", 300))
    values = action_values(hand.view(), (FOLD, CALL), Rates(0.3, 0.3, 0.4))
    assert values.chips[0] == -100 and values.situations[0] == ()
    assert values.situations[1] == ("preflop blind",)


def test_calling_all_in_is_worth_its_equity():
    hand = Hand("As Ah Ks Kh 2c 7d 9h Js 3c".split(), 1)
    hand.act(Action("raise", STACK))
    values = action_values(hand.view(), (FOLD, CALL), Rates(0, 0, 1)).chips
    assert values[1] == pytest.approx(0.70 * STACK, abs=0.05 * STACK)  # aces win about 85%


def test_a_short_stack_is_all_that_can_be_lost():
    hand = Hand("As Ah Ks Kh 2c 7d 9h Js 3c".split(), 1, 1500)
    hand.act(Action("raise", 400))
    raises = (Action("raise", 1499), Action("raise", 1500))
    # Raised again, the first one plays for the stack, and nobody can raise the second again.
    values = action_values(hand.view(), raises, Rates(0, 0.001, 1)).chips
    assert values[0] == pytest.approx(values[1], rel=0.01)
    assert values[1] == pytest.approx(0.70 * 1500, abs=0.05 * 1500)
    shoved = Hand("7s 2h Ks Kh As Qd 9h Js 3c".split(), 1, 1500)
    shoved.act(Action("raise", 1500))
    called = action_values(shoved.view(), (FOLD, CALL), Rates(0, 0, 1))
    # Everything is in, so nothing more is taken off for the betting still to come.
    even = action_values(shoved.view(), (FOLD, CALL), Rates(0, 0, 1),
                         AdaptSettings(behind_costs=0))
    assert called.chips[1] == even.chips[1] < 0


def test_a_raise_is_valued_by_the_answers_of_the_reader():
    """Types differ in the hands they hold, which only the reader's answers know."""
    class Folds(HandReader):
        def answers(self, state, table):
            return self.weights[:, None] * np.array([1.0, 0, 0])

    class Calls(Rates):
        def read(self, *hand):
            history, *hand = hand
            return Folds(self, *hand).read(history)

    view = river_view()
    values = action_values(view, (view.raise_to(600),), Calls(0, 1, 0))
    assert values.chips[0] == pytest.approx(300)


def test_strong_hands_prefer_callers_and_weak_hands_prefer_folders():
    bet = (CHECK, Action("raise", 600))
    gain = {}
    for hand in ("Ac Ah", "7s 2h"):
        view = river_view(hand)
        gain[hand] = [np.diff(action_values(view, bet, Rates(f, 1 - f, 0)).chips)[0]
                      for f in (0.1, 0.9)]
    assert gain["Ac Ah"][0] > gain["Ac Ah"][1] > 0
    assert gain["7s 2h"][0] < 0 < gain["7s 2h"][1]


def test_a_hand_that_is_behind_is_worth_less_before_the_river():
    hand = Hand("7s 2h Ks Kh As Qd 9h Js 3c".split(), 1)
    hand.act(CALL)
    hand.act(CHECK)
    even = AdaptSettings(behind_costs=0)
    harsh = AdaptSettings(behind_costs=100)
    values = [action_values(hand.view(), (CHECK,), Rates(0, 1, 0), s).chips[0]
              for s in (even, SETTINGS, harsh)]
    assert 0 > values[0] > values[1] >= values[2] == -100
    river = [action_values(river_view(), (CHECK,), Rates(0, 1, 0), s).chips[0]
             for s in (even, harsh)]
    assert river[0] == river[1]


def test_a_reraise_never_costs_more_than_giving_up():
    view = river_view()
    values = action_values(view, (CHECK, Action("raise", 600)), Rates(0, 0, 1)).chips
    assert values[1] == pytest.approx(-900, abs=0.01)


# How far to move


def test_no_difference_means_no_move():
    values = np.array([-100.0, 50.0, 80.0])
    assert shift(MIX, values, values, PLENTY, SURE, SETTINGS) is MIX


@pytest.mark.parametrize("trust, evidence", [(0, 1e6), (1, 0)])
def test_no_trust_or_evidence_means_no_move(trust, evidence):
    learned = np.array([0.0, 0.0, 9999.0])
    moved = shift(MIX, learned, np.zeros(3), np.full(3, evidence), trust * SURE, SETTINGS)
    assert moved == pytest.approx(MIX)


def test_the_move_never_passes_the_cap():
    rng = np.random.default_rng(1)
    for _ in range(500):
        baseline = rng.dirichlet(np.full(4, 0.3))
        settings = AdaptSettings(cap=rng.random())
        moved = shift(baseline, rng.normal(0, 1e6, 4), rng.normal(0, 1e6, 4),
                      np.full(4, 1e9), np.ones(4), settings)
        assert moved.min() >= 0 and moved.sum() == pytest.approx(1)
        assert np.abs(moved - baseline).sum() / 2 <= settings.cap + 1e-9


def test_the_move_grows_with_evidence_gain_and_trust():
    def size(n=20, gain=100, trust=0.5):
        learned = np.array([0.0, 0.0, gain])
        return shift(MIX, learned, np.zeros(3), np.full(3, n), trust * SURE, SETTINGS)[2] - MIX[2]

    assert 0 < size() < size(n=200) and size() < size(gain=1000) and size() < size(trust=1)


def test_the_move_goes_by_the_trust_in_the_action_it_moves_toward():
    def move(*trust):
        return shift(MIX, np.array([0.0, 0.0, 500.0]), np.zeros(3), PLENTY, np.array(trust), SETTINGS)[2] - MIX[2]

    assert move(1, 1, 0.25) == pytest.approx(move(1, 1, 1) / 4) and move(0, 0, 1) == move(1, 1, 1)


def test_an_action_the_baseline_avoids_must_be_good_in_itself():
    baseline, usual = np.array([1.0, 0.0]), np.array([0.0, -1000.0])
    better = np.array([0.0, -500.0])  # improved, but still worse than the baseline's choice
    assert shift(baseline, better, usual, PLENTY[:2], SURE[:2], SETTINGS) is baseline
    good = np.array([0.0, 500.0])
    assert shift(baseline, good, usual, PLENTY[:2], SURE[:2], SETTINGS)[1] > 0.5


def test_an_action_that_only_got_less_bad_is_not_enough():
    usual, learned = np.array([-100.0, -100.0, -900.0]), np.array([-100.0, -100.0, -500.0])
    assert shift(MIX, learned, usual, PLENTY, SURE, SETTINGS) is MIX


def test_a_reraise_is_never_called_for_more_than_the_stack():
    hand = Hand("Ac Ah Ks Kh Ad As 9h 9s 3c".split(), 1)  # four aces cannot lose
    hand.act(Action("raise", 4000))
    hand.act(CALL)
    for _ in range(2):
        hand.act(CHECK)
        hand.act(CHECK)
    values = action_values(hand.view(), (Action("raise", 5000),), Rates(0, 0, 1)).chips
    assert values[0] == pytest.approx(STACK, rel=1e-3)


def test_a_reraise_is_expected_to_triple_the_pot():
    hand = Hand("Ac Ah Ks Kh Ad As 9h 9s 3c".split(), 1)  # four aces cannot lose
    hand.act(Action("raise", 300))
    hand.act(CALL)
    for _ in range(2):
        hand.act(CHECK)
        hand.act(CHECK)
    # After a bet of 600 the bot has 900 in, so it plays for 2,700.
    values = action_values(hand.view(), (Action("raise", 600),), Rates(0, 0, 1)).chips
    assert values[0] == pytest.approx(2700, rel=1e-3)


def test_never_moves_toward_an_action_that_is_not_allowed():
    learned, allowed = np.array([0.0, 300.0, 9999.0]), np.array([True, True, False])
    moved = shift(MIX, learned, np.zeros(3), PLENTY, SURE, SETTINGS, allowed)
    assert moved is MIX  # the forbidden action is the only good one, so stay
    # Leaving a bad action behind is still fine.
    away = shift(MIX, np.array([0.0, 0.0, -9999.0]), np.zeros(3), PLENTY, SURE, SETTINGS, allowed)
    assert away[2] < MIX[2]


# The bot


def test_a_new_bot_plays_exactly_like_the_baseline(stub_strategy):
    frozen = AdaptiveBot(stub_strategy, OpponentModel(make_prior()), learning=False)
    for name in ("maniac", "calls-too-much"):
        assert (play_against(frozen, OPPONENTS[name](), 40)
                == play_against(GtoBot(stub_strategy), OPPONENTS[name](), 40))
    assert frozen.model.hands == 0


def test_bluffs_more_against_a_folder_and_less_against_a_caller(stub_strategy):
    view = river_view("7s 2h")
    base = stub_strategy.decide(view)
    raises = [i for i, a in enumerate(base.actions) if a.kind == "raise"]
    chance = {}
    for name, opponent in (("folder", Fixed(0.9, 0.0)), ("caller", Fixed(0.0, 0.0))):
        decision = trained(stub_strategy, opponent).decide(view)
        assert sum(decision.probabilities) == pytest.approx(1)
        chance[name] = sum(decision.probabilities[i] for i in raises)
    usual = sum(base.probabilities[i] for i in raises)
    assert chance["caller"] < usual < chance["folder"]


def test_values_are_compared_with_the_baselines_own_habits(stub_strategy, monkeypatch):
    asked = []
    real = adaptive.action_values
    monkeypatch.setattr(adaptive, "action_values", lambda view, actions, beliefs, settings:
                        asked.append(beliefs) or real(view, actions, beliefs, settings))
    bot = trained(stub_strategy, Fixed(0.9, 0.0), 40)
    asked.clear()
    bot.decide(river_view())
    assert asked == [bot.model, bot.model.prior]


def test_a_strong_player_without_a_leak_is_no_reason_to_move(stub_strategy, monkeypatch):
    """How strong players differ from the baseline must not look like a leak, however sure the bot is."""
    model = OpponentModel(make_prior())
    for logs in model.models["leaks"]._logs.values():
        logs[:, logs.shape[1] // 2] = 1000.0  # the leaks are in order, with none in the middle
    monkeypatch.setattr(OpponentModel, "best", "leaks")
    monkeypatch.setattr(OpponentModel, "trust", 1.0)
    bot, view = AdaptiveBot(stub_strategy, model, learning=False), river_view("7s 2h")
    base = stub_strategy.decide(view)
    assert bot.adjust(view, base).probabilities == pytest.approx(base.probabilities)
    # Compared with the baseline's own habits, the same player would seem to have a leak.
    monkeypatch.setattr(OpponentModel, "usual", model.prior)
    assert bot.adjust(view, base).probabilities != pytest.approx(base.probabilities)


def test_each_action_is_answered_in_the_pot_with_the_call():
    view, actions = river_view(), (CHECK, Action("raise", 600), Action("raise", 9700))
    assert action_values(view, actions, Rates(0.4, 0.5, 0.1)).pots == (600, 1800, 20000)
    hand = Hand("Ks Kh 7s 2h As Qd 9h Js 3c".split(), 1)
    hand.act(Action("raise", 300))  # to a big blind of 100, so 400 before the call and 600 with it
    actions = (FOLD, CALL, Action("raise", 1000))
    assert action_values(hand.view(), actions, Rates(0.4, 0.5, 0.1)).pots == (600, 600, 2000)


def test_no_move_without_trust_in_the_pot_with_the_bet_to_call(stub_strategy):
    bot, view = trained(stub_strategy, Fixed(0.9, 0.0), 60), river_view("7s 2h")
    base = stub_strategy.decide(view)
    assert bot.adjust(view, base).probabilities != pytest.approx(base.probabilities)
    bot.model.trust_in_pot = lambda pot: 1.0 if pot < 600 else 0.0
    assert bot.adjust(view, base) is base
    hand = Hand("Ks Kh 7s 2h As Qd 9h Js 3c".split(), 1)
    hand.act(Action("raise", 300))
    base = stub_strategy.decide(hand.view())
    assert bot.adjust(hand.view(), base) is base


def test_a_bet_counts_on_a_habit_only_as_far_as_it_holds_in_the_pot_of_the_answer(stub_strategy, monkeypatch):
    """The bot went all in from small pots against someone who calls too much there, and lost 50 big blinds per
    100 hands to them, because they play well in big pots."""
    model = OpponentModel(make_prior())
    monkeypatch.setattr(OpponentModel, "best", "strength")
    monkeypatch.setattr(OpponentModel, "usual", Rates(0.6, 0.4, 0))
    monkeypatch.setattr(OpponentModel, "read", lambda model, *hand: Rates(0.1, 0.9, 0).read(*hand))
    monkeypatch.setattr(OpponentModel, "evidence", lambda model, situation: 1e6)
    base = Decision((CHECK, Action("raise", 600), Action("raise", 9700)), (0.8, 0.15, 0.05), "stub")
    bot, view = AdaptiveBot(stub_strategy, model, learning=False), river_view("Ac Ad")

    def moves(in_big_pots, in_front=1.0):
        model.trust_in_pot = lambda pot: in_front if pot <= 2000 else in_big_pots
        return np.array(bot.adjust(view, base).probabilities) - base.probabilities

    always, doubtful, never = (moves(trust) for trust in (1.0, 0.5, 0.0))
    assert always[2] > 0.8 and never[1] > 0.4 and always[1] < 0 and never[2] < 0
    # Half the trust halves the move and what the bet is expected to win beyond the usual.
    values, usual = (action_values(view, base.actions, beliefs).chips
                     for beliefs in (Rates(0.1, 0.9, 0), Rates(0.6, 0.4, 0)))
    values[2] = (values[2] + usual[2]) / 2
    expected = shift(np.array(base.probabilities), values, usual, PLENTY, np.array([1, 1, 0.5]), bot.settings)
    assert doubtful == pytest.approx(expected - base.probabilities) and 0 < doubtful[2] < always[2] / 2
    # With the same trust in every pot nothing is in doubt about the big ones. The bot only moves less.
    assert moves(0.5, in_front=0.5) == pytest.approx(always / 2)


def test_who_calls_too_much_only_in_small_pots_is_not_put_all_in_from_them(stub_strategy):
    def all_in(limit):
        """How often the bot bets 97 big blinds into 6 with top pair, after 200 hands."""
        view = river_view("Ac 7d")
        base = Decision((CHECK, Action("raise", 600), Action("raise", 9700)), (0.6, 0.4, 0.0), "stub")
        return np.mean([AdaptiveBot(stub_strategy, learned(OnlyInSmallPots(Caller, limit, seed), 200, seed),
                                    learning=False).adjust(view, base).probabilities[2] for seed in range(2)])

    assert all_in(2000) < 0.3 and all_in(2 * STACK) > 0.7


def test_folding_counts_the_evidence_of_the_other_actions(stub_strategy, monkeypatch):
    given = []
    real = adaptive.shift
    monkeypatch.setattr(adaptive, "shift", lambda *args: given.append(args[3]) or real(*args))
    bot = trained(stub_strategy, Fixed(0.0, 0.6), 60)
    given.clear()
    hand = Hand("7s 2h Ks Kh As Qd 9h Js 3c".split(), 1)
    hand.act(Action("raise", 300))
    decision = bot.decide(hand.view())
    fold = decision.actions.index(FOLD)
    assert given[0][fold] == given[0].max() > 0


@pytest.mark.parametrize("opponent", [
    Fixed(0.9, 0.0), Fixed(0.0, 0.0), Fixed(0.3, 0.6), OPPONENTS["maniac"]()])
def test_never_raises_over_a_bet_more_than_the_baseline(stub_strategy, opponent):
    more = {"over a bet": [], "first": []}

    class Watched(AdaptiveBot):
        def adjust(self, view, base):
            decision = super().adjust(view, base)
            change = sum(new - old for a, new, old in zip(
                base.actions, decision.probabilities, base.probabilities) if a.kind == "raise")
            more["over a bet" if view.to_call else "first"].append(change)
            return decision

    play_against(Watched.fresh(stub_strategy, make_prior()), opponent, 80)
    assert max(more["over a bet"]) <= 1e-9
    assert min(more["over a bet"]) < 0 or max(more["first"]) > 0


@pytest.mark.parametrize("name", ["maniac", "random", "always-all-in"])
def test_plays_legally_and_within_the_cap(stub_strategy, name):
    bot = AdaptiveBot.fresh(stub_strategy, make_prior())
    limit, moves = bot.settings.cap + 1e-9, []

    class Checked(AdaptiveBot):
        def adjust(self, view, base):
            decision = super().adjust(view, base)
            new, old = np.array(decision.probabilities), np.array(base.probabilities)
            assert new.min() >= 0 and new.sum() == pytest.approx(1)
            assert np.abs(new - old).sum() / 2 <= limit and decision.actions == base.actions
            moves.append(np.abs(new - old).sum())
            return decision

    bot = Checked(stub_strategy, bot.model)
    play_against(bot, OPPONENTS[name](), 60)  # the table refuses illegal actions
    assert max(moves) > 0 and sum(bot.sources.values()) == len(moves) >= 60


def test_a_fixed_model_does_not_learn(stub_strategy):
    model = trained(stub_strategy, Fixed(0.9, 0.0), 40).model
    before = copy.deepcopy(model.models["leaks"]._logs)
    bot = AdaptiveBot(stub_strategy, model, learning=False)
    play_against(bot, OPPONENTS["maniac"](), 20)
    after = model.models["leaks"]._logs
    assert model.hands == 40 and all((before[k] == after[k]).all() for k in before)




@pytest.mark.parametrize("stack, uses", [(4999, False), (5000, True)])
def test_short_stacks_are_played_and_remembered_as_the_baseline_would(stub_strategy, stack, uses):
    bot = AdaptiveBot.fresh(stub_strategy, make_prior())
    hand = Hand("As Ah Ks Kh 2c 7d 9h Js 3c".split(), 0, stack)
    hand.act(CALL)
    record = HandRecord(0, 0, hand.holes[0], tuple(hand.history), None, stack)
    bot.hand_over(record)
    assert bot.model.hands == int(uses)
    bot.model.gains["leaks"] = bot.model.over_strong["leaks"] = 100.0  # full trust
    for _ in range(200):
        bot.model.models["leaks"].learn(record, [(PublicState(1), None, 0, 1.0)])
    view = Hand("As Ah Ks Kh 2c 7d 9h Js 3c".split(), 0, stack).view()
    asked = []
    bot.model.read = lambda *args: asked.append(1) or bot.model.prior.read(*args)
    bot.adjust(view, stub_strategy.decide(view))
    assert bool(asked) == uses

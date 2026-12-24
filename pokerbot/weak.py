"""Weak players who make the mistakes that people make, to measure what the bot wins from them.

The older scripted opponents (`opponents`, `practice`) go by how many hands theirs beats, with one
hard limit, or play the baseline with one fault. People do neither. `Person` looks at a hand the way
a beginner does: a top pair, a flush draw, two high cards, nothing. Its `Habits` say how it plays
each of those, and it is not consistent: near a limit it goes either way.

A kind of player, such as "station", is a set of habits. No two people of a kind are the same, so
every session meets a new one whose habits all differ a little, from `Kind.meet`.

`PRACTICE` is for building and tuning the bot. The players in `weak_final` are only for final
tests: do not read that file if you work on the bot. `python -m pokerbot.score` plays both sets.
"""

import math
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from random import Random

import eval7

from pokerbot.cards import EVAL7, RANKS, preflop_class
from pokerbot.strategy import Decision
from pokerbot.table import BIG_BLIND, FOLD, PlayerActed, View

HANDS_OF = {"pair": 6, "s": 4, "o": 12}  # how many ways to deal each sort of starting hand
# How good a hand feels, from 0 to 1. Bets and calls start at some point on this scale.
NOTHING, HIGH_CARDS, ACE_HIGH = 0.08, 0.2, 0.28
LOW_PAIR, MIDDLE_PAIR, TOP_PAIR, OVERPAIR = 0.38, 0.48, 0.6, 0.72
TWO_PAIR, TRIPS, SET, STRAIGHT, FLUSH, FULL_HOUSE = 0.82, 0.86, 0.91, 0.93, 0.95, 0.99
ON_THE_BOARD = 0.45  # a straight or better that everyone has
SURE = (OVERPAIR + TWO_PAIR) / 2  # better than this feels too good to fold to one bet
SHARE, POINT, FACTOR = "share", "point", "factor"  # how a habit differs between people


def habit(varies: str, default: float):
    return field(default=default, metadata={"varies": varies})


@dataclass(frozen=True, slots=True)
class Habits:
    """How one person plays. The defaults are fitted to real casual players."""

    # Before the flop: the share of all starting hands with which they do something.
    opens: float = habit(SHARE, 0.56)  # raise first, from the button
    limps: float = habit(SHARE, 0.35)  # of the rest, only call the big blind from the button
    raises_limps: float = habit(SHARE, 0.26)
    defends: float = habit(SHARE, 0.61)  # do not fold to a first raise
    reraises: float = habit(SHARE, 0.15)
    stands: float = habit(SHARE, 0.35)  # do not fold to a second raise
    all_in_with: float = habit(SHARE, 0.04)  # raise once more
    fears_raises: float = habit(FACTOR, 0.45)  # how fast those shares shrink with the price
    likes_aces: float = habit(FACTOR, 1.5)
    likes_suited: float = habit(FACTOR, 2.0)
    open_size: float = habit(FACTOR, 2.9)  # in big blinds

    # After the flop: how good a hand must feel, from 0 to 1.
    calls_with: float = habit(POINT, 0.27)  # a bet of half the pot on the flop
    raises_with: float = habit(POINT, 0.77)
    bets_with: float = habit(POINT, 0.59)
    fears_size: float = habit(FACTOR, 0.11)  # added to `calls_with` each time the bet doubles
    fears_later: float = habit(FACTOR, 0.05)  # added on the turn, and again on the river
    fears_reraise: float = habit(FACTOR, 0.16)  # added when a bet is raised
    chases: float = habit(FACTOR, 0.3)  # how much better a good draw makes a hand feel

    # The chance of betting with a hand too weak to call with.
    continues: float = habit(SHARE, 0.48)  # on the flop, after raising last before it
    barrels: float = habit(SHARE, 0.39)  # on the turn and river, after betting last before it
    stabs: float = habit(SHARE, 0.1)  # otherwise
    river_bluffs: float = habit(FACTOR, 1.2)  # times that, on the river
    bluff_raises: float = habit(SHARE, 0.16)  # when facing a bet
    traps: float = habit(SHARE, 0.15)  # the chance of only checking or calling with a great hand

    bet_size: float = habit(FACTOR, 0.65)  # the usual bet, as a share of the pot
    raise_times: float = habit(FACTOR, 3.0)  # a raise, as a multiple of the bet
    tell: float = habit(POINT, 0.6)  # how much bigger a bet is with a better hand
    acts_like: float = habit(POINT, 0.64)  # how good a hand its bluffs show by their size
    unsteady: float = habit(FACTOR, 0.05)  # how blurred all the limits are

    def vary(self, rng: Random, amount: float = 1.0) -> "Habits":
        """Another person of the same kind."""
        changed = {}
        for entry in fields(self):
            value, step = getattr(self, entry.name), rng.gauss(0, 1) * amount
            how = entry.metadata["varies"]
            if how == POINT:
                value += 0.04 * step
            elif how == FACTOR:
                value *= math.exp(0.15 * step)
            elif 0 < value < 1:
                value = 1 / (1 + (1 / value - 1) * math.exp(-0.5 * step))
            changed[entry.name] = value
        return Habits(**changed)


@dataclass(frozen=True, slots=True)
class Feel:
    """A hand after the flop, as a casual player sees it."""

    made: float  # what they have, on the scale above
    draw: float  # what they may still get: 1 is a good draw, 0 is none


def _straight_ranks(ranks: set[int]) -> int:
    """The highest card of the best straight in `ranks`, or -1. An ace also counts as a one."""
    low = {rank + 1 for rank in ranks} | ({0} if 12 in ranks else set())
    return max((top for top in range(4, 14) if all(top - i in low for i in range(5))), default=-1)


@lru_cache(maxsize=1 << 17)
def feel(hole: tuple[str, ...], board: tuple[str, ...]) -> Feel:
    """What a casual player thinks of `hole` on `board`."""
    return Feel(_made(hole, board), _draw(hole, board) if len(board) < 5 else 0.0)


def _made(hole, board) -> float:
    mine = sorted((RANKS.index(card[0]) for card in hole), reverse=True)
    shared = sorted({RANKS.index(card[0]) for card in board}, reverse=True)
    kind = eval7.handtype(eval7.evaluate([EVAL7[card] for card in hole + board]))
    if len(board) == 5 and eval7.evaluate([EVAL7[card] for card in board]) == eval7.evaluate(
            [EVAL7[card] for card in hole + board]):
        return ON_THE_BOARD if kind not in ("High Card", "Pair", "Two Pair", "Trips") else NOTHING
    if kind in ("Full House", "Quads", "Straight Flush"):
        return FULL_HOUSE
    if kind == "Flush":
        return FLUSH
    counts = [sum(card[0] == RANKS[rank] for card in board) for rank in mine]
    if kind == "Straight":
        value = STRAIGHT
    elif kind == "Trips" and any(counts):
        value = SET if mine[0] == mine[1] else TRIPS
    elif mine[0] == mine[1]:
        above = sum(rank > mine[0] for rank in shared)
        value = (OVERPAIR + 0.005 * mine[0] if not above
                 else MIDDLE_PAIR if above == 1 else LOW_PAIR)
    elif all(counts):
        value = TWO_PAIR
    elif any(counts):
        paired, kicker = (mine[0], mine[1]) if counts[0] else (mine[1], mine[0])
        place = shared.index(paired)
        value = (TOP_PAIR, MIDDLE_PAIR)[place] if place < 2 else LOW_PAIR
        value += (0.1 if place == 0 else 0.04) * kicker / 12
    elif mine[0] == 12:
        return ACE_HIGH
    elif mine[1] > shared[0]:
        return HIGH_CARDS
    else:
        return NOTHING + 0.006 * mine[0]
    suits = [card[1] for card in board]
    ranks = {RANKS.index(card[0]) for card in board}
    # Four cards to a flush or straight on the board frighten anyone who does not have it.
    scary = max(map(suits.count, suits)) >= 4 or any(
        _straight_ranks(ranks | {rank}) >= 0 for rank in range(13))
    return value * 0.8 if scary and kind != "Straight" else value


def _draw(hole, board) -> float:
    cards = hole + board
    if eval7.handtype(eval7.evaluate([EVAL7[card] for card in cards])) not in (
            "High Card", "Pair", "Two Pair", "Trips"):
        return 0.0
    suits = [card[1] for card in cards]
    flush = any(suits.count(card[1]) == 4 for card in hole)
    ranks, shared = ({RANKS.index(card[0]) for card in some} for some in (cards, board))
    outs = sum(_straight_ranks(ranks | {rank}) > _straight_ranks(shared | {rank})
               for rank in range(13))
    straight = 0.9 if outs >= 2 else 0.4 if outs else 0.0
    return min(1.2, max(flush, straight) + 0.3 * min(flush, straight))


@lru_cache(maxsize=1024)
def favourites(likes_aces: float, likes_suited: float) -> dict[str, float]:
    """The place of each starting hand in someone's taste, from 0 (the best) to 1."""
    liked = {}
    for a, high in enumerate(RANKS):
        for b, low in enumerate(RANKS[:a + 1]):
            if a == b:
                liked[high + low] = 15 + 0.9 * a, HANDS_OF["pair"]
                continue
            close = {1: 1.5, 2: 0.8}.get(a - b, 0.0)
            score = a + 0.7 * b + close + likes_aces * (high == "A")
            liked[high + low + "s"] = score + likes_suited, HANDS_OF["s"]
            liked[high + low + "o"] = score, HANDS_OF["o"]
    places, before = {}, 0
    for name, (_, ways) in sorted(liked.items(), key=lambda item: -item[1][0]):
        places[name] = (before + ways / 2) / 1326
        before += ways
    return places


def _likely(distance: float, blur: float) -> float:
    """The chance of doing something that starts at a limit, this far past it."""
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, distance / blur))))


class Person:
    """Plays by `habits`. What it does depends only on what it can see, never on the past."""

    def __init__(self, habits: Habits = Habits()):
        self.habits = habits

    def new_hand(self):
        pass

    def act(self, view: View, rng: Random):
        return self.decide(view).pick(rng)

    def decide(self, view: View) -> Decision:
        """The exact chance of every action."""
        if view.street == "preflop":
            going_on, raising, sizes = self._before_flop(view)
        else:
            going_on, raising, sizes = self._after_flop(view)
        if not view.can_raise:
            going_on, raising, sizes = max(going_on, raising), 0.0, {}
        if not view.to_call:
            going_on = 1.0
        going_on = max(going_on, raising)
        chances = {FOLD: 1 - going_on} if view.to_call else {}
        chances[view.passive] = going_on - raising
        for amount, share in sizes.items():
            action = self._raise(view, amount)
            chances[action] = chances.get(action, 0.0) + raising * share
        return Decision(tuple(chances), tuple(chances.values()), "habits")

    @staticmethod
    def _raise(view: View, amount: float):
        """People bet round numbers, and put in the rest when most of it would be in already."""
        action = view.raise_to(50 * round(amount / 50))
        most = view.max_raise_to
        return view.raise_to(most) if action.raise_to > 0.6 * most else action

    def _before_flop(self, view):
        h = self.habits
        place = favourites(h.likes_aces, h.likes_suited)[preflop_class(view.hole)]
        raises = _raises(view)

        def with_share(share):
            # What someone does rarely, they do with the same few hands nearly every time.
            return _likely(share - place, h.unsteady * min(0.8, 4 * share)) if share > 0 else 0.0

        highest = max(view.street_bets)
        if not raises:
            first = view.seat == view.button
            raising = with_share(h.opens if first else h.raises_limps)
            limping = with_share(h.opens + (1 - h.opens) * h.limps)
            return limping, raising, {h.open_size * BIG_BLIND * (1 if first else 1.3): 1.0}
        if raises == 1 and view.seat == view.button:
            # After only calling, people seldom fold to a small raise, and seldom raise again. Those
            # who fold more to other raises also do so here.
            limped = h.opens + (1 - h.opens) * h.limps
            folds_more = (1 - h.defends) / (1 - Habits().defends)
            kept = (1.8 * BIG_BLIND / highest) ** (1.7 * h.fears_raises * folds_more)
            still = with_share(h.opens + (limped - h.opens) * min(1.0, kept))
            return (still / (with_share(limped) or 1.0), h.reraises / 3,
                    {highest * h.raise_times: 1.0})
        # The shares are for the usual sizes: 2.5, 8 and 22 big blinds. They shrink for more.
        usual = (2.5, 8, 22)[min(raises, 3) - 1] * BIG_BLIND
        smaller = min(1.3, (usual / highest) ** h.fears_raises)
        calling = (h.defends, h.stands, 1.5 * h.all_in_with)[min(raises, 3) - 1]
        raising = (h.reraises, h.all_in_with, h.all_in_with)[min(raises, 3) - 1]
        return (with_share(min(0.97, calling * smaller)), with_share(raising * min(1, smaller)),
                {highest * h.raise_times: 1.0})

    def _after_flop(self, view):
        h, hand = self.habits, feel(view.hole, view.board)
        late = {"flop": 0, "turn": 1, "river": 2}[view.street]
        need = h.calls_with + h.fears_later * late
        great = 1 - h.traps * _likely(hand.made - 0.76, h.unsteady)
        if not view.to_call:
            value = _likely(hand.made - h.bets_with, 2 * h.unsteady)
            led = _led_before(view)
            # Betting the flop after raising is a routine, whatever the hand. Later bluffs are not.
            weak = 1 if led and not late else 1 - _likely(hand.made - need, h.unsteady)
            bluff = h.stabs if not led else h.barrels if late else h.continues
            if late == 2:
                bluff *= h.river_bluffs
            bluff = min(1.0, bluff * (1 + hand.draw)) * weak
            return 1.0, value * great + (1 - value) * bluff, self._sizes(view, hand.made)
        before = view.pot - view.to_call
        size = max(-3.0, min(3.0, math.log2(view.to_call / before / 0.5)))
        if _raises(view) == 1:
            # Bets over the pot scare people more for each doubling, up to about twice the pot. But no
            # single bet makes them give up two pair or better.
            again = 0.0
            need = min(SURE, need + h.fears_size * min(3.0, size + 0.7 * max(0.0, size - 1)))
        else:
            # After a raise its size matters less, and not at all from the size of the pot on.
            again = h.fears_reraise
            need += h.fears_size * min(1.0, size) / 2 + again
        draw = hand.draw * (0.6 if late else 1)  # with one card to come, half the chances are gone
        feels = max(hand.made, min(hand.made, 0.4) + h.chases * draw)
        going_on = _likely(feels - need, h.unsteady)
        value = _likely(hand.made - h.raises_with - again / 2, h.unsteady) * great
        # Most raises without a good hand are made with a draw, and few on the river.
        often = h.bluff_raises * (1 + 2 * draw) * (1, 0.4, 0.15)[late]
        bluff = min(1.0, often) * (1 - going_on)
        # Calling chances leave out the raises, so that a bluff takes from hands that would fold.
        raising = value * going_on + bluff
        return going_on + bluff, raising, {max(view.street_bets) * h.raise_times: 1.0}

    def _sizes(self, view, made):
        """Three bets around the usual one. A tell moves the choice between them."""
        h = self.habits
        shown = made if made >= LOW_PAIR * 0.8 else h.acts_like
        weights = [weight * math.exp(6 * h.tell * step * (shown - 0.6))
                   for step, weight in ((-1, 0.25), (0, 0.5), (1, 0.25))]
        return {h.bet_size * times * view.pot: weight / sum(weights)
                for times, weight in zip((0.6, 1.0, 1.45), weights)}


def _raises(view: View) -> int:
    """How often someone has bet or raised on this street."""
    return sum(isinstance(event, PlayerActed) and event.street == view.street
               and event.action.kind == "raise" for event in view.history)


def _led_before(view: View) -> bool:
    """Whether this player made the last bet or raise before this street."""
    last = [event.seat for event in view.history if isinstance(event, PlayerActed)
            and event.action.kind == "raise" and event.street != view.street]
    return bool(last) and last[-1] == view.seat


@dataclass(frozen=True, slots=True)
class Known:
    """A decision of someone whose habits are known, before their cards are."""

    view: View
    actions: tuple


class KnownPerson:
    """How a `Person` plays, in the form that `attack.Attacker` reads.

    The attacker may bet half the pot, the pot, twice the pot, or everything.
    """

    def __init__(self, person: Person):
        self.person = person
        self.decide = person.decide
        self._alike = {}

    def spot(self, view: View) -> Known:
        if not view.can_raise:
            return Known(view, ())
        pot, bet = view.pot + view.to_call, max(view.street_bets)
        sizes = [bet + pot // 2, bet + pot, bet + 2 * pot, view.max_raise_to]
        return Known(view, tuple(dict.fromkeys(map(view.raise_to, sizes))))

    def card_group(self, hole, board):
        """One hand that stands for all those which this person plays the same way."""
        key = feel(hole, board) if board else preflop_class(hole)
        return self._alike.setdefault((board, key), hole)

    def decide_for(self, spot: Known, group) -> Decision:
        return self.person.decide(replace(spot.view, hole=group))


@dataclass(frozen=True, slots=True)
class Kind:
    """A kind of weak player. `meet` finds a new one, who differs a little from all others."""

    habits: Habits
    variation: float = 1.0
    play: type = Person

    def meet(self, name: str) -> Person:
        """The same name always gives the same person."""
        return self.play(self.habits.vary(Random(f"person-{name}"), self.variation))


AVERAGE = Habits()
# Fitted to real people with each mistake, except the two that say otherwise: see WEAK-PLAYERS.md.
PRACTICE = {
    # Folds too little: calls with any pair, and often with less.
    "station": Kind(replace(AVERAGE, opens=0.5, limps=0.45, defends=0.69, reraises=0.13,
                            calls_with=0.15, raises_with=0.65, bets_with=0.53, fears_size=0.08,
                            fears_later=0.04, fears_reraise=0.32, continues=0.35, barrels=0.46,
                            stabs=0.02, river_bluffs=3.3, bluff_raises=0.1)),
    # Waits for good hands, and folds to pressure without one.
    "nit": Kind(replace(AVERAGE, opens=0.44, limps=0.07, raises_limps=0.2, defends=0.31,
                        reraises=0.13, stands=0.28, calls_with=0.34, raises_with=0.8,
                        fears_size=0.17, fears_reraise=0.14, barrels=0.26, stabs=0.03,
                        river_bluffs=1.4, bluff_raises=0.14, tell=0.7)),
    # Raises and bets with almost anything, and does not slow down.
    "maniac": Kind(replace(AVERAGE, opens=0.83, limps=0.15, raises_limps=0.36, defends=0.56,
                           reraises=0.35, stands=0.45, all_in_with=0.08, calls_with=0.34,
                           raises_with=0.81, bets_with=0.58, fears_size=0.17, fears_reraise=0.06,
                           continues=0.79, barrels=0.71, stabs=0.41, river_bluffs=0.7,
                           bluff_raises=0.29, tell=1.0, acts_like=0.56)),
    # Plays many hands, but gives up on the flop unless it helped.
    "fit-or-fold": Kind(replace(AVERAGE, opens=0.52, limps=0.56, raises_limps=0.31, defends=0.69,
                                calls_with=0.34, raises_with=0.78, bets_with=0.57, fears_size=0.14,
                                fears_later=0.02, fears_reraise=0.06, continues=0.44,
                                barrels=0.35, stabs=0.13, bluff_raises=0.1, tell=0.85)),
    # Raises before the flop and bets it nearly every time, then stops without a real hand.
    "one-shot": Kind(replace(AVERAGE, opens=0.72, limps=0.09, defends=0.51, reraises=0.18,
                             stands=0.4, all_in_with=0.06, calls_with=0.32, raises_with=0.86,
                             bets_with=0.67, fears_size=0.17, fears_later=0.04,
                             fears_reraise=0.15, continues=0.79, barrels=0.15, stabs=0.12,
                             river_bluffs=1.0, bluff_raises=0.2, tell=0.7)),
    # Overrates draws: calls at nearly any price with one. Otherwise the average player.
    "chaser": Kind(replace(AVERAGE, defends=0.66, likes_suited=4.5, chases=0.7)),
    # Calls small bets with nearly anything and folds to big ones.
    "cheapskate": Kind(replace(AVERAGE, opens=0.61, limps=0.31, defends=0.57, stands=0.43,
                               calls_with=0.23, fears_size=0.23, continues=0.5, barrels=0.42,
                               tell=0.9)),
    # Checks and calls with great hands, and bets poor ones. Otherwise the average player.
    "slow-player": Kind(replace(AVERAGE, traps=0.75, stabs=0.2, barrels=0.5)),
}

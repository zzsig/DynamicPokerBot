"""Weak players who make the mistakes that people make, to measure what the bot wins from them.

The older scripted opponents (`opponents`, `practice`) go by how many hands theirs beats, with one
hard limit, or play the baseline with one fault. People do neither. `Person` looks at a hand the way
a beginner does: a top pair, a flush draw, two high cards, nothing. Its `Habits` say how it plays
each of those, and it is not consistent: near a limit it goes either way.

A kind of player, such as "station", is a set of habits. No two people of a kind are the same, so
every session meets a new one whose habits all differ a little, from `Kind.meet`.

With fewer than 60 big blinds people go all in more, and each plays a little differently than with more.

`PRACTICE` is for building and tuning the bot. The players in `weak_final` are only for final
tests: do not read that file if you work on the bot. `python -m pokerbot.score` plays both sets.
"""

import math
from dataclasses import dataclass, field, fields, replace
from functools import lru_cache
from random import Random

import eval7

# In this order, so that `score.people_version` still gives this code the version of older results.
from pokerbot.game.cards import EVAL7, RANKS, preflop_class
from pokerbot.strategies.strategy import Decision
from pokerbot.game.table import BIG_BLIND, FOLD, STREETS, PlayerActed, View

HANDS_OF = {"pair": 6, "s": 4, "o": 12}  # how many ways to deal each sort of starting hand
# How good a hand feels, from 0 to 1. Bets and calls start at some point on this scale.
NOTHING, HIGH_CARDS, ACE_HIGH = 0.08, 0.2, 0.28
LOW_PAIR, MIDDLE_PAIR, TOP_PAIR, OVERPAIR = 0.38, 0.48, 0.6, 0.72
TWO_PAIR, TRIPS, SET, STRAIGHT, FLUSH, FULL_HOUSE = 0.82, 0.86, 0.91, 0.93, 0.95, 0.99
ON_THE_BOARD = 0.45  # a straight or better that everyone has
SURE = (OVERPAIR + TWO_PAIR) / 2  # better than this feels too good to fold to one bet
GREAT = 0.76  # about this good is great: checked or only called with by some, but seldom folded
NO_HOPE = 0.18  # with less than this nobody calls on the river, however small the bet is
LATE = {"flop": 0, "turn": 1, "river": 2}
# By street: how much less often people raise when they act first, and how much more or less often
# they check a great hand when acting first or second.
RAISES_FIRST = (0.85, 0.7, 0.3)
HIDES = {True: (2.1, 1.5, 1.2), False: (1.4, 1.0, 0.4)}
# The habits are fitted to hands with 60 to 160 big blinds. The rest is only for hands with fewer.
SHORT = 60
# The same person plays a little differently then: up to so many big blinds, by so much (`vary`).
MOVES = ((17, 0.9), (SHORT, 0.6))
# With so many big blinds, half of the raises before the flop put in all of them at once: the first
# raise of a hand, the second, and later ones.
ALL_IN_WITH = (5, 17, 60)
# How many big blinds an all in before the flop may cost until people call it with fewer hands than
# usual, and how fast these get fewer when it costs more: after one, two and more raises.
ALL_IN_CALLS = ((2, 1.3), (8, 1.75), (15, 1.0))
SHARE, POINT, FACTOR = "share", "point", "factor"  # how a habit differs between people


def habit(varies: str, default: float):
    return field(default=default, metadata={"varies": varies})


@dataclass(frozen=True, slots=True)
class Habits:
    """How one person plays. The defaults are fitted to real casual players."""

    # Before the flop: the share of all starting hands with which they do something.
    opens: float = habit(SHARE, 0.57)  # raise first, from the button
    limps: float = habit(SHARE, 0.34)  # of the rest, only call the big blind from the button
    raises_limps: float = habit(SHARE, 0.28)
    defends: float = habit(SHARE, 0.59)  # do not fold to a first raise
    reraises: float = habit(SHARE, 0.15)
    stands: float = habit(SHARE, 0.43)  # do not fold to a second raise
    all_in_with: float = habit(SHARE, 0.044)  # raise once more
    fears_raises: float = habit(FACTOR, 0.45)  # how fast those shares shrink with the price
    likes_aces: float = habit(FACTOR, 6.0)
    likes_suited: float = habit(FACTOR, 6.3)
    likes_close: float = habit(FACTOR, 8.5)  # cards next to each other, such as 8 and 7
    mixes: float = habit(FACTOR, 0.1)  # how blurred those shares are
    open_size: float = habit(FACTOR, 2.9)  # in big blinds

    # After the flop: how good a hand must feel, from 0 to 1.
    calls_with: float = habit(POINT, 0.18)  # a bet of half the pot on the flop
    raises_with: float = habit(POINT, 0.72)
    bets_with: float = habit(POINT, 0.58)
    fears_size: float = habit(FACTOR, 0.17)  # added to `calls_with` each time the bet doubles
    fears_later: float = habit(FACTOR, 0.01)  # added on the turn, and again on the river
    fears_reraise: float = habit(FACTOR, 0.15)  # added when a bet is raised
    chases: float = habit(FACTOR, 0.3)  # how much better a good draw makes a hand feel

    # The chance of betting with a hand too weak to call with.
    continues: float = habit(SHARE, 0.49)  # on the flop, after raising last before it
    barrels: float = habit(SHARE, 0.26)  # on the turn and river, after betting last before it
    stabs: float = habit(SHARE, 0.2)  # when the other player has shown weakness
    river_bluffs: float = habit(FACTOR, 1.53)  # times that, on the river
    bluff_raises: float = habit(SHARE, 0.08)  # when facing a bet

    leads: float = habit(SHARE, 0.1)  # the chance of betting into whoever bet or raised last
    traps: float = habit(SHARE, 0.13)  # the chance of checking a great hand
    flat_calls: float = habit(SHARE, 0.81)  # the chance of only calling a bet with a great hand

    bet_size: float = habit(FACTOR, 0.59)  # the usual bet, as a share of the pot
    raise_times: float = habit(FACTOR, 3.0)  # a raise, as a multiple of the bet
    tell: float = habit(SHARE, 0.43)  # how much bigger a bet is with a better hand
    acts_like: float = habit(POINT, 0.68)  # how good a hand its bluffs show by their size
    wavers: float = habit(FACTOR, 0.13)  # how blurred the limit for calling is before the river
    hunches: float = habit(SHARE, 0.38)  # the chance of folding a hand that is not great anyway
    unsteady: float = habit(FACTOR, 0.05)  # how blurred the other limits after the flop are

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
def favourites(likes_aces: float, likes_suited: float, likes_close: float) -> dict[str, float]:
    """The place of each starting hand in someone's taste, from 0 (the best) to 1."""
    liked = {}
    for a, high in enumerate(RANKS):
        for b, low in enumerate(RANKS[:a + 1]):
            if a == b:
                liked[high + low] = 20 + 1.6 * a, HANDS_OF["pair"]
                continue
            close = likes_close * {1: 1, 2: 0.75, 3: 0.5}.get(a - b, 0)
            score = a + 0.5 * b + close + likes_aces * (high == "A")
            liked[high + low + "s"] = score + likes_suited, HANDS_OF["s"]
            liked[high + low + "o"] = score, HANDS_OF["o"]
    places, before = {}, 0
    for name, (_, ways) in sorted(liked.items(), key=lambda item: -item[1][0]):
        places[name] = (before + ways / 2) / 1326
        before += ways
    return places


@lru_cache(maxsize=1 << 16)
def _limit(share: float, blur: float) -> float:
    """The place in someone's taste around which they stop, to play this share of all hands."""
    if blur < 0.01:
        return share
    share = max(1e-9, min(1 - 1e-9, share))
    return blur * (math.log(math.expm1(share / blur)) - math.log1p(-math.exp((share - 1) / blur)))


def _likely(distance: float, blur: float) -> float:
    """The chance of doing something that starts at a limit, this far past it."""
    return 1 / (1 + math.exp(-max(-50.0, min(50.0, distance / blur))))


class Person:
    """Plays by `habits`. What it does depends only on what it can see, never on the past."""

    def __init__(self, habits: Habits = Habits(), name: str = ""):
        self.habits, self.name = habits, name

    def new_hand(self):
        pass

    def act(self, view: View, rng: Random):
        return self.decide(view).pick(rng)

    def decide(self, view: View) -> Decision:
        """The exact chance of every action."""
        habits, short = self.habits, view.stack < SHORT * BIG_BLIND
        if short:
            moves = next(by for most, by in MOVES if view.stack <= most * BIG_BLIND)
            habits = _moved(habits, self.name, moves)
        if view.street == "preflop":
            going_on, raising, sizes = self._before_flop(view, habits, short)
        else:
            going_on, raising, sizes = self._after_flop(view, habits)
        if not view.can_raise:
            going_on, raising, sizes = max(going_on, raising), 0.0, {}
        if not view.to_call:
            going_on = 1.0
        going_on = max(going_on, raising)
        chances = {FOLD: 1 - going_on} if view.to_call else {}
        chances[view.passive] = going_on - raising
        at_once = _all_in_at_once(view) if short and sizes else 0.0
        for amount, share in sizes.items():
            action = self._raise(view, amount, 0.95 if short else 0.6)
            chances[action] = chances.get(action, 0.0) + raising * share * (1 - at_once)
        if at_once:
            action = view.raise_to(view.max_raise_to)
            chances[action] = chances.get(action, 0.0) + raising * at_once
        return Decision(tuple(chances), tuple(chances.values()), "habits")

    @staticmethod
    def _raise(view: View, amount: float, most_of_it: float):
        """People bet round numbers, and put in the rest when most of it would be in already."""
        action = view.raise_to(50 * round(amount / 50))
        most = view.max_raise_to
        return view.raise_to(most) if action.raise_to > most_of_it * most else action

    def _before_flop(self, view, h, short):
        place = favourites(h.likes_aces, h.likes_suited, h.likes_close)[preflop_class(view.hole)]
        raises, all_in = _raises(view), short and not view.can_raise  # the other player is

        def with_share(share, blur=h.mixes):
            return _likely(_limit(share, blur) - place, blur)

        def of_those(share, so_far):
            # Among the hands that people have played so far, how good one is matters little.
            blur = 4 * h.mixes
            return _likely(_limit(share, blur) - min(1.0, place / so_far), blur)

        highest = max(view.street_bets)
        plays = max(1e-9, h.opens + (1 - h.opens) * h.limps)
        if not raises:
            size = h.open_size * BIG_BLIND
            if view.seat != view.button:
                return 1.0, with_share(h.raises_limps), {1.3 * size: 1.0}
            playing = with_share(plays)
            return playing, playing * of_those(h.opens / plays, plays), {size: 1.0}
        if raises == 1 and view.seat == view.button:
            # After only calling, people seldom fold to a small raise, and raise only their best
            # hands. Those who fold more to other raises also do so here.
            folds_more = (1 - h.defends) / (1 - Habits().defends)
            usual, price = (1.2, view.to_call) if all_in else (2.3, highest)
            kept = min(1.0, (usual * BIG_BLIND / price)
                       ** (1.55 * h.fears_raises * folds_more))
            return (of_those(kept, plays), with_share(h.reraises / 2, h.mixes / 2),
                    {highest * h.raise_times: 1.0})
        # The shares are for the usual sizes: 2.5, 8 and 22 big blinds. They shrink for more.
        usual = (2.5, 8, 22)[min(raises, 3) - 1] * BIG_BLIND
        smaller = min(1.3, (usual / highest) ** h.fears_raises)
        calling = h.defends if raises == 1 else h.stands
        raising = h.reraises if raises == 1 else h.all_in_with
        if all_in:
            calling = (h.defends, h.stands, 2.5 * h.reraises)[min(raises, 3) - 1]
            usual, faster = ALL_IN_CALLS[min(raises, 3) - 1]
            smaller = min(1.3, (usual * BIG_BLIND / view.to_call) ** (faster * h.fears_raises))
        elif raises > 1:  # with few big blinds more hands are worth it
            raising *= max(1.0, 45 * BIG_BLIND / view.stack)
        if raises > 2 and not all_in:
            # Whoever raised a raise seldom gives up when raised again, unless that costs a lot.
            # Those who fold more to a second raise also do so here.
            folds_more = (1 - h.stands) / (1 - Habits().stands)
            cheap = (13 if raises == 3 else 32) * BIG_BLIND
            kept = min(1.0, (cheap / highest) ** (h.fears_raises * folds_more))
            return (of_those(kept, h.reraises), with_share(1.3 * raising),
                    {highest * h.raise_times: 1.0})
        return (with_share(min(0.97, calling * smaller)), with_share(raising * min(1, smaller)),
                {highest * h.raise_times: 1.0})

    def _after_flop(self, view, h):
        hand = feel(view.hole, view.board)
        late = LATE[view.street]
        need = h.calls_with + h.fears_later * late
        great = _likely(hand.made - GREAT, h.unsteady)
        if not view.to_call:
            return 1.0, self._betting(view, h, hand, need, great), self._sizes(view, h, hand.made)
        before, first = view.pot - view.to_call, view.seat != view.button
        price = view.to_call / before
        size = max(-3.0, min(3.0, math.log2(price / 0.5)))
        if _raises(view) == 1:
            # Bets over the pot scare people more for each doubling, up to about twice the pot. But no
            # single bet makes them give up two pair or better.
            again = 0.0
            need = min(SURE, need + h.fears_size * min(3.0, size + 0.7 * max(0.0, size - 1)))
        else:
            # After a raise its size matters less, and not at all from the size of the pot on.
            again = h.fears_reraise
            need += h.fears_size * min(1.0, size) / 2 + again
        need += 0.035 if first else -0.035  # acting first is harder
        if late == 2:
            need = max(need, NO_HOPE)
        draw = hand.draw * (0.6 if late else 1)  # with one card to come, half the chances are gone
        feels = max(hand.made, min(hand.made, 0.4) + h.chases * draw)
        going_on = _likely(feels - need, h.unsteady if late == 2 else h.wavers)
        # People are not strict: they call with poor hands, and give up some good ones on a hunch,
        # but less often when it costs little.
        going_on *= 1 - h.hunches * (1 if late == 2 else 0.5) * min(1.0, 2 * price)
        going_on += (1 - going_on) * _likely(feels - GREAT, h.unsteady)
        value = _likely(hand.made - h.raises_with - again / 2, h.unsteady)
        # The very best hands are only called with by those who nearly always do so with great ones.
        value *= 1 - h.flat_calls ** (8 if hand.made > 0.9 else 1) * great
        seldom = RAISES_FIRST[late] + (1 - RAISES_FIRST[late]) * great if first else 1.0
        value *= seldom
        # Other raises come from all hands, more often from draws, and less often on later streets.
        bluff = min(1.0, h.bluff_raises * (1 + hand.draw) * (1, 0.6, 0.3)[late] * seldom)
        raising = value * going_on
        raising += (1 - raising) * bluff
        return (going_on + (1 - going_on) * bluff, raising,
                {max(view.street_bets) * h.raise_times: 1.0})

    @staticmethod
    def _betting(view, h, hand, need, great):
        """The chance of betting when nobody has bet yet on this street."""
        late, first = LATE[view.street], view.seat != view.button
        last, fresh = _last_raise(view)
        led = last == view.seat
        # A good pair is bet more often when nobody has shown strength, or nobody can act after it.
        bold = late and last is None or late == 2 and not first
        value = _likely(hand.made - h.bets_with + 0.06 * bold, 2 * h.unsteady)
        if first and fresh and not led:
            # Nearly everyone checks to the player who bet or raised last, whatever they hold. Only
            # on the river great hands are bet more often.
            return min(1.0, h.leads * (1 + 2.5 * great * (late == 2)))
        # Great hands are checked more before the river, when first to act, and by those who did not
        # bet or raise last.
        hides = h.traps * HIDES[first][late] * (1 if led else 1.8)
        bluff = h.stabs if not led else h.barrels if late else h.continues
        if first and last is None:
            bluff /= 2  # nobody has shown weakness yet
        if late == 2:  # hands that may win without a bet are not bluffs any more
            bluff *= h.river_bluffs * (1 - _likely(hand.made - max(need, NO_HOPE), h.unsteady))
        return (value * (1 - min(0.95, hides) * great)
                + (1 - value) * min(1.0, bluff * (1 + hand.draw)))

    @staticmethod
    def _sizes(view, h, made):
        """Three bets around the usual one. A tell moves the choice between them."""
        late = LATE[view.street]
        shown = made if made >= LOW_PAIR * 0.8 else h.acts_like
        weights = [weight * math.exp(6 * h.tell * step * (shown - 0.6))
                   for step, weight in ((-1, 0.25), (0, 0.5), (1, 0.25))]
        # Sizes spread out on later streets. Without a raise before the flop the pot is so small
        # that people bet more of it.
        usual = h.bet_size * (1, 0.85, 0.85)[late] * (1.35 if view.pot < 3 * BIG_BLIND else 1)
        apart = (0.45, 0.7, 0.8)[late]
        return {usual * math.exp(step * apart) * view.pot: weight / sum(weights)
                for step, weight in zip((-1, 0, 1), weights)}


@lru_cache(maxsize=1 << 12)
def _moved(habits: Habits, name: str, by: float) -> Habits:
    """The habits of the same person with few big blinds."""
    return habits.vary(Random(f"short-{name}"), by)


def _all_in_at_once(view: View) -> float:
    """The chance that a bet or raise with few big blinds is all of them, whatever the usual size."""
    if view.street == "preflop":
        most = ALL_IN_WITH[min(_raises(view), 2)] * BIG_BLIND
        return 1 / (1 + (view.stack / most) ** 2)
    left = (view.stacks[view.seat] - view.to_call) / (view.pot + view.to_call)
    return 1 / (1 + 3 * left ** 2)


def _raises(view: View) -> int:
    """How often someone has bet or raised on this street."""
    return sum(isinstance(event, PlayerActed) and event.street == view.street
               and event.action.kind == "raise" for event in view.history)


def _last_raise(view: View) -> tuple[int | None, bool]:
    """Who bet or raised last when nobody has on this street, and whether it was on the one before."""
    last = [event for event in view.history if isinstance(event, PlayerActed)
            and event.action.kind == "raise"]
    if not last:
        return None, False
    return last[-1].seat, STREETS.index(last[-1].street) == STREETS.index(view.street) - 1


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
        return self.play(self.habits.vary(Random(f"person-{name}"), self.variation), name)


AVERAGE = Habits()
# Fitted to real people with each mistake, except the two that say otherwise: see WEAK-PLAYERS.md.
PRACTICE = {
    # Folds too little: calls with any pair, and often with less.
    "station": Kind(replace(AVERAGE, opens=0.51, limps=0.45, raises_limps=0.24, defends=0.67,
                            reraises=0.13, stands=0.5, calls_with=0.084, fears_later=-0.01,
                            fears_reraise=0.28, continues=0.41, barrels=0.23, stabs=0.15,
                            river_bluffs=1.85, bluff_raises=0.05, leads=0.06, acts_like=0.6,
                            hunches=0.15)),
    # Waits for good hands, and folds to pressure without one.
    "nit": Kind(replace(AVERAGE, opens=0.44, limps=0.057, raises_limps=0.21, defends=0.31,
                        reraises=0.13, stands=0.32, calls_with=0.34, raises_with=0.78,
                        fears_size=0.2, fears_reraise=0.04, barrels=0.22, stabs=0.17,
                        river_bluffs=0.89, bluff_raises=0.11, leads=0.08, tell=0.29)),
    # Raises and bets with almost anything, and does not slow down.
    "maniac": Kind(replace(AVERAGE, opens=0.83, limps=0.14, raises_limps=0.37, defends=0.55,
                           reraises=0.34, stands=0.47, all_in_with=0.077, calls_with=0.26,
                           raises_with=0.77, fears_size=0.2, fears_later=-0.01, fears_reraise=0.08,
                           continues=0.78, barrels=0.48, stabs=0.58, river_bluffs=1.12,
                           bluff_raises=0.2, leads=0.23, traps=0.1, tell=0.47, acts_like=0.63)),
    # Plays many hands, but gives up on the flop unless it helped.
    "fit-or-fold": Kind(replace(AVERAGE, opens=0.53, limps=0.55, raises_limps=0.31, defends=0.68,
                                stands=0.5, all_in_with=0.033, calls_with=0.33, fears_later=-0.03,
                                fears_reraise=0.0, river_bluffs=1.25, leads=0.16, bet_size=0.56,
                                tell=0.53)),
    # Raises before the flop and bets it nearly every time, then stops without a real hand.
    "one-shot": Kind(replace(AVERAGE, opens=0.73, limps=0.083, defends=0.5, reraises=0.18,
                             all_in_with=0.063, calls_with=0.25, bets_with=0.62, fears_size=0.2,
                             fears_later=-0.01, fears_reraise=0.12, continues=0.78, barrels=0.074,
                             stabs=0.23, river_bluffs=1.34, bluff_raises=0.12, leads=0.06,
                             traps=0.095, bet_size=0.63, tell=0.31)),
    # Overrates draws: calls at nearly any price with one. Otherwise the average player.
    "chaser": Kind(replace(AVERAGE, defends=0.66, likes_suited=14.0, likes_close=14.0, chases=0.7)),
    # Calls small bets with nearly anything and folds to big ones.
    "cheapskate": Kind(replace(AVERAGE, opens=0.61, limps=0.3, stands=0.51, calls_with=0.2,
                               fears_size=0.29, fears_later=0.04, fears_reraise=0.13,
                               continues=0.52, barrels=0.22, stabs=0.15, river_bluffs=1.26,
                               traps=0.11, hunches=0.11)),
    # Checks and only calls with great hands, and bets poor ones. Otherwise the average player.
    "slow-player": Kind(replace(AVERAGE, bets_with=0.66, continues=0.59, barrels=0.35, stabs=0.27,
                                leads=0.13, traps=0.19, flat_calls=0.94)),
    # Bets much with great hands and little with weak ones. Otherwise the average player.
    "open-book": Kind(replace(AVERAGE, tell=0.97, acts_like=0.62)),
}

"""The public side of a hand: the betting so far and the kind of decision a player faces."""

from dataclasses import dataclass

from pokerbot.game.table import BIG_BLIND, SMALL_BLIND, STACK, BoardDealt, Hand

FOLD_, PASSIVE_, RAISE_ = range(3)
KIND = {"fold": FOLD_, "check": PASSIVE_, "call": PASSIVE_, "raise": RAISE_}


@dataclass(frozen=True, slots=True)
class HandRecord:
    """A finished hand as one player saw it. `shown` is None unless there was a showdown."""

    seat: int
    button: int
    hole: tuple[str, ...]
    history: tuple
    shown: tuple[str, ...] | None
    stack: int = STACK


def record_hand(hand: Hand, seat: int) -> HandRecord:
    """What `seat` may remember of a finished hand. Folded cards stay hidden."""
    shown = hand.holes[1 - seat] if hand.folded is None else None
    return HandRecord(seat, hand.button, hand.holes[seat], tuple(hand.history), shown,
                      hand.stack)


class PublicState:
    """Follows the betting from the public history alone."""

    def __init__(self, button: int, stack: int = STACK):
        self.stack = stack
        self.button = button
        self.street = "preflop"
        self.board: tuple[str, ...] = ()
        self.bets = [0, 0]
        self.paid = [0, 0]
        self.raises = 0
        self.last_raiser = None  # on the streets before this one
        self.quiet = False  # whether nobody bet on the street before, if that was after the flop came
        self._raiser = None
        for seat, amount in ((button, SMALL_BLIND), (1 - button, BIG_BLIND)):
            self.bets[seat] = self.paid[seat] = min(amount, stack)

    def copy(self) -> "PublicState":
        new = object.__new__(PublicState)
        new.__dict__.update(self.__dict__, bets=self.bets[:], paid=self.paid[:])
        return new

    def apply(self, event) -> None:
        if isinstance(event, BoardDealt):
            self.quiet = self.street != "preflop" and not self.raises
            self.street = event.street
            self.board += tuple(event.cards)
            self.bets, self.raises = [0, 0], 0
            self.last_raiser = self._raiser
        else:
            self.bets[event.seat] += event.paid
            self.paid[event.seat] += event.paid
            if event.action.kind == "raise":
                self.raises += 1
                self._raiser = event.seat

    def after_raise(self, seat: int, raise_to: int) -> "PublicState":
        new = self.copy()
        new.paid[seat] += raise_to - new.bets[seat]
        new.bets[seat] = raise_to
        new.raises += 1
        new._raiser = seat
        return new

    def pot(self, seat: int) -> int:
        """The chips in the middle once `seat` has called any bet."""
        return sum(self.paid) + self.to_call(seat)

    def to_call(self, seat: int) -> int:
        return min(max(self.bets) - self.bets[seat], self.stack - self.paid[seat])

    def can_raise(self, seat: int) -> bool:
        # Stacks are equal, so if the other player is all in, calling takes everything.
        return self.stack - self.paid[seat] > self.to_call(seat)

    def situation(self, seat: int) -> str:
        """The kind of decision `seat` faces. Similar decisions share one name."""
        owed = self.to_call(seat)
        if not owed:
            if self.street == "preflop":
                return "preflop free"
            aggressor = {None: "after no raise", seat: "after raising"}.get(
                self.last_raiser, "after calling")
            return f"{self.street} free {aggressor}"
        if self.street == "preflop" and not self.raises:
            return "preflop blind"
        price = owed / (sum(self.paid) - owed)  # the bet as a share of the pot before it
        size = ("all-in" if not self.can_raise(seat) else "small" if price <= 0.4
                else "medium" if price <= 0.8 else "large")
        # A player who limped in chose to play, unlike one facing the first raise.
        limped = self.street == "preflop" and self.raises == 1 and seat == self.button
        faced = "raised" if self.raises > 1 else "limped, bet" if limped else "bet"
        return f"{self.street} {faced} {size}"


def price(state: PublicState, seat: int) -> float:
    """What `seat` must pay to call, as a share of the pot after calling."""
    owed = state.to_call(seat)
    return owed / (sum(state.paid) + owed)


def walk(history, button: int, stack: int = STACK):
    """(state before the event, event) for every event. The states are shared: copy to keep."""
    state = PublicState(button, stack)
    for event in history:
        yield state, event
        state.apply(event)

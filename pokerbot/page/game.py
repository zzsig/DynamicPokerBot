"""The games of one person against the bot, for the page that `play.py` opens."""

from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from random import Random, SystemRandom

import numpy as np

from pokerbot.adapting.adaptive import AdaptiveBot
from pokerbot.adapting.exploit import ExploitStrategy
from pokerbot.adapting.rates import group
from pokerbot.game.public import KIND, record_hand, walk
from pokerbot.game.table import BIG_BLIND, FOLD, STACK, Action, Hand, PlayerActed, View
from pokerbot.measuring.luck import board_luck
from pokerbot.page.saved_hands import MOST_CHIPS, read_hands, save_hand
from pokerbot.shared.cli import add_line
from pokerbot.solving.flop import check_library
from pokerbot.solving.search import SearchStrategy
from pokerbot.strategies.strategy import Decision

YOU, BOT = 0, 1
RECENT_HANDS = 20
RECENT_DECISIONS = 50


class Refused(Exception):
    """A request that does not fit the state of the game."""


@dataclass(frozen=True, slots=True)
class Choice:
    """One decision of the bot, with what the baseline would have played.

    There is no `base` where the bot solved against your habits. Working that out as well would
    make you wait about twice as long.
    """

    view: View
    base: Decision | None
    adapted: Decision
    action: Action

    @property
    def moved(self) -> float:
        """The share of its play that the bot moved away from the baseline."""
        return sum(abs(new - old) for new, old in
                   zip(self.adapted.probabilities, self.base.probabilities)) / 2


@dataclass
class Habit:
    """What you did in one group of situations. `yours` and `usual` have folds, calls and raises."""

    count: int = 0
    yours: np.ndarray = field(default_factory=lambda: np.zeros(3))
    usual: np.ndarray = field(default_factory=lambda: np.zeros(3))  # of most players


class Game:
    """One person against one bot, in one game after another.

    Nothing here is safe to share by threads.
    """

    def __init__(self, strategy, prior, file: Path, rng: Random | None = None):
        self.strategy, self.prior, self.file = strategy, prior, file
        self.rng = rng or SystemRandom()
        self.flop_play = False  # whether to solve against your habits from the flop on
        self._clear()
        self._catch_up()
        self._deal()

    def _catch_up(self):
        """Go through the saved hands."""
        for number, (hand, chips) in enumerate(read_hands(self.file)):
            if number % 500 == 0:
                print(f"Learning from your saved hands, from number {number + 1:,}...", flush=True)
            if hand is None:  # you had asked for a new game
                self._begin(chips)
                continue
            if chips is not None:
                self.chips = chips
            self.hand = hand
            self._count()
            if chips is None:
                self.first_hand = len(self.results)
            else:
                self._count_game()
                self._carry_over()

    def _clear(self):
        self.start = self.chips = (STACK, STACK)  # yours and the bot's, before the current hand
        self.first_hand = 0  # how many hands were finished before this game began
        self.games = [0, 0]  # won by you and by the bot
        self.bot = AdaptiveBot.fresh(self.strategy, self.prior)
        self.results: list[int] = []  # your chips won in each hand
        self.adjusted: list[int] = []  # the same without the luck of the board cards
        self.recent: list[dict] = []
        self.moves = deque(maxlen=RECENT_DECISIONS)  # from finished hands since the start
        self.habits = defaultdict(Habit)  # by street and group of situations

    def _deal(self):
        self.hand = Hand.deal(self.rng, len(self.results) % 2, min(self.chips))
        self.choices: list[Choice] = []
        self.revealed = False
        self._choose_solver()
        self._let_bot_act()

    def _choose_solver(self):
        """Decide how the bot plays this hand from the flop on. That must not change once it is
        there, because it takes its own earlier play in the hand into account. It knows your habits
        up to now, so every hand needs a new one."""
        self.solver = None
        if self.flop_play:
            settings = replace(self.strategy.settings, first_street="flop")
            self.solver = ExploitStrategy(self.strategy.base, self.bot.model, settings,
                                          self.bot.settings)

    # What the person can do. `hand` and `step` say what they were looking at, so that a double
    # click or a second browser tab cannot act on something they have not seen.

    def act(self, hand: int, step: int, kind: str, raise_to: int = 0) -> None:
        self._check_current(hand, step)
        if self.hand.finished:
            raise Refused("The hand is over")
        action = Action(kind, raise_to) if kind == "raise" else Action(kind)
        if action == FOLD and not self.hand.view().to_call:
            raise Refused("You can check for free")
        try:
            self.hand.act(action)
        except ValueError as error:
            raise Refused(str(error)) from error
        self._let_bot_act()

    def next_hand(self, hand: int) -> None:
        self._check_current(hand)
        if not self.hand.finished:
            raise Refused("Finish this hand first")
        self._carry_over()
        self._deal()

    def new_game(self, hand: int, you: int, bot: int) -> None:
        """Leave this game, which then counts for nobody, and start one with these stacks."""
        self._check_current(hand)
        you_acted = any(isinstance(event, PlayerActed) and event.seat == YOU
                        for event in self.hand.history)
        if you_acted and not self.hand.finished:
            raise Refused("Finish this hand first")
        if min(you, bot) < BIG_BLIND or you + bot > MOST_CHIPS:
            raise Refused(f"Each stack must be at least 1 big blind, and both together at most "
                          f"{MOST_CHIPS // BIG_BLIND}")
        self._begin((you, bot))
        add_line(self.file, {"new_game": self.start})
        self._deal()

    def _begin(self, chips: tuple[int, int]) -> None:
        self.start = self.chips = chips
        self.first_hand = len(self.results)

    def _carry_over(self) -> None:
        """Set the stacks for the next hand, or for a new game if this one is over."""
        self.chips = self.chips_after()
        if not all(self.chips):
            self._begin(self.start)

    def _count_game(self) -> None:
        after = self.chips_after()
        if not all(after):
            self.games[YOU if after[YOU] else BOT] += 1

    def chips_after(self) -> tuple[int, int]:
        """What each player has now that the hand is over."""
        won = self.hand.winnings()
        return self.chips[YOU] + won[YOU], self.chips[BOT] + won[BOT]

    def reveal(self, hand: int) -> None:
        self._check_current(hand)
        if not self.hand.finished:
            raise Refused("The bot's cards stay hidden until the hand is over")
        self.revealed = True

    def set_flop_play(self, on: bool) -> None:
        """Solve against your habits from the flop on, or stop that. A hand that has its flop goes
        on as it began."""
        if on:
            if not isinstance(self.strategy, SearchStrategy):
                raise Refused("The bot was started with --no-solve, so it cannot work out the flop")
            try:
                check_library()
            except RuntimeError as error:  # a C part is missing
                raise Refused(str(error).rstrip(".")) from error
        self.flop_play = on
        if not self.hand.board:
            self._choose_solver()

    def start_over(self) -> None:
        """Forget everything about this player. The old hands stay in a file of their own."""
        if self.file.exists():
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            self.file.rename(self.file.with_name(f"hands-until-{stamp}.jsonl"))
        self._clear()
        self._deal()

    @property
    def number(self) -> int:
        """The current hand, counted from 1."""
        return len(self.results) + (not self.hand.finished)

    def _check_current(self, hand, step=None):
        if hand != self.number or step not in (None, len(self.hand.history)):
            raise Refused("The table has moved on")

    def _let_bot_act(self):
        while not self.hand.finished and self.hand.actor == BOT:
            view = self.hand.view()
            if self.solver and view.street in self.solver.solved_streets:
                base, adapted = None, self.solver.decide(view)
            else:
                base = self.strategy.decide(view)
                adapted = self.bot.adjust(view, base)
            action = adapted.pick(self.rng)
            self.choices.append(Choice(view, base, adapted, action))
            self.hand.act(action)
        if self.hand.finished:
            save_hand(self.file, self.hand, self.chips)
            self._count()
            self._count_game()
            self.moves.extend(choice.moved for choice in self.choices if choice.base)

    def _count(self):
        """Add the finished hand to the results, and let the bot learn from it."""
        hand = self.hand
        self.bot.hand_over(record_hand(hand, BOT))
        self.results.append(hand.winnings()[YOU])
        self.adjusted.append(round(self.results[-1] - board_luck(hand)))
        shown = hand.folded is None
        self.recent = [*self.recent, {
            "number": len(self.results), "cards": hand.holes[YOU], "board": hand.board,
            "bot_cards": hand.holes[BOT] if shown else None, "won": self.results[-1],
        }][-RECENT_HANDS:]
        if hand.stack < self.bot.settings.smallest_stack:
            return
        for state, event in walk(hand.history, hand.button, hand.stack):
            if isinstance(event, PlayerActed) and event.seat == YOU:
                situation = state.situation(YOU)
                habit = self.habits[state.street, group(situation)]
                habit.count += 1
                habit.yours[KIND[event.action.kind]] += 1
                habit.usual += self.prior.rates(situation)

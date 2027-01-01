"""Play many hands between two bots and report the result in big blinds per 100 hands.

Every deal is played twice with the seats and cards swapped, so both bots get the same cards.
When the players are all in before the river, the result is averaged over every possible board,
or over many of them before the flop. Both remove luck without changing the average result.
"""

import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from random import Random

from pokerbot.game.cards import DECK, compare
from pokerbot.game.table import BIG_BLIND, STACK, Hand
from pokerbot.shared.parallel import run_parallel

ALL_IN_BOARDS = 500  # tried before the flop, where there are too many to try them all


@dataclass(frozen=True, slots=True)
class Result:
    """Winnings in big blinds per 100 hands, with the half-width of the 95% range."""

    rate: float
    margin: float
    hands: int

    def __str__(self):
        return f"{self.rate:+8.1f} ± {self.margin:.1f} bb/100 over {self.hands:,} hands"


def summarize(samples: list[float], hands_per_sample: int) -> Result:
    """`samples` are independent average winnings per hand, in chips."""
    n = len(samples)
    mean = math.fsum(samples) / n
    variance = math.fsum((x - mean) ** 2 for x in samples) / (n - 1)
    scale = 100 / BIG_BLIND
    return Result(mean * scale, 1.96 * math.sqrt(variance / n) * scale, n * hands_per_sample)


def play_hand(hand: Hand, bots, rngs) -> float:
    """Play a hand to the end and return seat 0's winnings in chips."""
    for bot in bots:
        bot.new_hand()
    all_in_board = None
    while not hand.finished:
        seat, board = hand.actor, hand.board
        hand.act(bots[seat].act(hand.view(), rngs[seat]))
        if hand.finished and hand.folded is None and len(board) < 5:
            all_in_board = board
    if all_in_board is None:
        return hand.winnings()[0]
    # Sorting the hands gives the same boards when the deal is replayed with the cards swapped.
    seed = repr(sorted(hand.holes)) + repr(all_in_board)
    return average_all_in(hand, all_in_board, Random(seed))


def average_all_in(hand: Hand, board, rng: Random) -> float:
    return average_result(hand.holes, board, rng, ALL_IN_BOARDS) * min(hand.contributed)


def average_result(holes, board, rng: Random, boards: int) -> float:
    """The first hand's average showdown result (1 win, 0 tie, -1 loss) over the cards to come.

    With at most two cards to come this is exact. Otherwise it tries `boards` random ones.
    """
    known = holes[0] + holes[1] + board
    rest = [card for card in DECK if card not in known]
    missing = 5 - len(board)
    if missing <= 2:
        runouts = list(combinations(rest, missing))
    else:
        runouts = [tuple(rng.sample(rest, missing)) for _ in range(boards)]
    return sum(compare(*holes, board + runout) for runout in runouts) / len(runouts)


def play_deal(bot, opponent, seed: int, index: int, stack: int = STACK) -> float:
    """The bot's average winnings per hand over one deal played from both sides."""
    deck = Random(f"deal-{seed}-{index}").sample(DECK, 9)
    swapped = deck[2:4] + deck[0:2] + deck[4:]
    button = index % 2
    total = 0.0
    for side, cards in enumerate((deck, swapped)):
        rngs = [Random(f"{name}-{seed}-{index}-{side}") for name in ("bot", "opponent")]
        # The bot keeps seat 0; swapping the cards and the button swaps everything else.
        total += play_hand(Hand(cards, button ^ side, stack), (bot, opponent), rngs)
    return total / 2


@dataclass(frozen=True)
class Match:
    result: Result
    sources: Counter  # how often the bot's decisions came from each source, by street
    samples: list[float]  # the bot's average winnings per hand in each deal, in chips


def play_match(bot, opponent, deals: int, seed: int = 1, workers: int = 1,
               stack: int = STACK) -> Match:
    def job(index):
        bot.sources = Counter()
        return play_deal(bot, opponent, seed, index, stack), bot.sources

    played = run_parallel(job, deals, workers)
    sources = sum((counts for _, counts in played), Counter())
    samples = [value for value, _ in played]
    return Match(summarize(samples, hands_per_sample=2), sources, samples)

"""The order in which training draws the boards, and how much each one counts."""

import numpy as np
from numpy.random import default_rng  # otherwise it loads on first use, and a Ctrl-C then is lost

from pokerbot.game.suits import different_flops, flop_weight

ROUND = 22_100       # boards until each flop came up as often as it does in real play
FIRST_FLOPS = 175    # so many flops come first, for FIRST_BOARDS boards
FIRST_BOARDS = 15_000


def weight(numbers: np.ndarray) -> np.ndarray:
    """How much boards count in the averages. Later ones count much more, because the strategy was
    better by then."""
    return numbers ** 3


class BoardOrder:
    """All boards of a training, in an order that only depends on the seed."""

    def __init__(self, seed: int):
        self.seed, self.first_boards = seed, FIRST_BOARDS
        flops = [flop for flop, _ in different_flops()]
        self._decks = np.array([np.setdiff1d(np.arange(52), flop) for flop in flops])
        self._weights = np.array([flop_weight(number) for number in range(len(flops))])
        # Similar flops are close to each other in the list, so these are of all kinds.
        places = (np.arange(FIRST_FLOPS) + 0.5) * ROUND / FIRST_FLOPS
        self.first_flops = np.searchsorted(np.cumsum(self._weights), places, side="right")

    def draw(self, first: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        """The boards from number `first` on, each with the player who learns, and how often each
        one's flop had come up by then. This starts again after `first_boards`.

        Before that, each round has all of the first flops once. After it, a round has 22,100
        boards, and every flop comes up as often as it does in real play. In 49 visits of a flop,
        every turn card comes up once, and the players learn there in turns."""
        end, parts = first + count, []
        if first < self.first_boards:
            once = np.bincount(self.first_flops, minlength=len(self._weights))
            parts.append(self._rounds(0, once, first, min(end, self.first_boards)))
        if end > self.first_boards:
            parts.append(self._rounds(1, self._weights, max(first - self.first_boards, 0),
                                      end - self.first_boards))
        boards, visits = (np.concatenate(part) for part in zip(*parts))
        return boards.astype(np.int32), visits

    def _rounds(self, part: int, weights: np.ndarray, first: int,
                end: int) -> tuple[np.ndarray, np.ndarray]:
        """The boards from `first` to `end` of a part of the training. In each round, a flop comes
        up as often as its weight says."""
        size = weights.sum()
        flops = np.repeat(np.arange(len(weights)), weights)
        copies = np.arange(size) - np.repeat(np.cumsum(weights) - weights, weights)
        rng = default_rng((self.seed, part, 0))
        begin = rng.integers(49, size=len(weights))
        step = rng.choice([step for step in range(49) if step % 7], len(weights))
        boards, visits = [], []
        for number in range(first // size, (end - 1) // size + 1):
            rng = default_rng((self.seed, part, 1, number))
            here = rng.permutation(flops)
            visit = np.empty(size, dtype=np.int64)
            visit[np.argsort(here, kind="stable")] = copies
            visit += number * weights[here]
            turn = (begin[here] + step[here] * visit) % 49
            river = (turn + rng.integers(1, 49, size)) % 49
            boards.append(np.stack([here, self._decks[here, turn], self._decks[here, river],
                                    (begin[here] + visit) % 2], 1))
            visits.append(visit + 1)
        there = slice(first % size, first % size + end - first)
        return np.concatenate(boards)[there], np.concatenate(visits)[there]

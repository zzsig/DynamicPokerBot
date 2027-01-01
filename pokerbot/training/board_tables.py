"""Tables about flops, turns and rivers that the trainer needs before it starts."""

import os
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

from pokerbot.game.suits import (
    SUIT_ORDERS, board_numbers, different_boards, different_flops, flop_weight,
    rename,
)
from pokerbot.strategies.trained import MAX_MARGIN, RIVER_GROUPS
from pokerbot.training.c_trainer import BINS, CLASSES, FLOP_HANDS, c_functions

RIVER_MARGINS = 1950  # different numbers of hands beaten minus hands lost to
ENDS = "flop_ends.npy"


def turn_table() -> np.ndarray:
    """For a flop's number and a turn card: 32 times the board's number, plus the suit change that
    turns these cards into that board."""
    numbers = board_numbers("turn")
    table = np.zeros((len(different_flops()), 52), dtype=np.uint32)
    for flop, (board, same) in enumerate(different_flops()):
        for card in set(range(52)) - set(board):
            suits = min(same, key=lambda suits: rename(card, suits))
            number = numbers[*board, rename(card, suits)]
            table[flop, card] = number << 5 | SUIT_ORDERS.index(suits)
    return table


def river_groups(folder: Path) -> np.ndarray:
    """The river group for each number of hands beaten minus hands lost to, plus MAX_MARGIN.

    A folder without them gets slumbot2019's, which are numbered as they first come up when going
    through every board and hand in order. That takes about 20 seconds.
    """
    path = folder / RIVER_GROUPS
    if not path.exists():
        groups, known = np.full(2 * MAX_MARGIN + 1, -1, dtype=np.int32), 0
        boards = different_boards("river")
        while known < RIVER_MARGINS:
            some = np.array(list(islice(boards, 20_000)), dtype=np.uint8)
            known = c_functions().all_hands_number(some, len(some), known, groups)
        np.save(path, groups)
    groups = np.load(path)
    if (groups >= 0).sum() < RIVER_MARGINS:
        raise ValueError(f"{RIVER_GROUPS} has no group for some hands")
    return np.maximum(groups, 0).astype(np.uint16)


def flop_ends(folder: Path) -> np.ndarray:
    """For each flop, hand and step of strength: on how many of the 1,081 turns and rivers the hand
    ends in that step. The steps are equal parts of the hands beaten minus hands lost to. This takes
    half a minute, so the folder keeps it."""
    path = folder / ENDS
    if not path.exists():
        flops = np.array([flop for flop, _ in different_flops()], dtype=np.uint8)
        table = np.zeros((len(flops), FLOP_HANDS, BINS), dtype=np.uint16)
        all_hands_ends = c_functions().all_hands_ends
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            list(pool.map(lambda flop, ends: all_hands_ends(flop, ends.ctypes.data), flops,
                          table))
        part = path.with_name(path.name + ".part")
        with open(part, "wb") as file:
            np.save(file, table)
        part.replace(path)
    return np.load(path)


def flop_steps(ends: np.ndarray, preflop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which of BINS equally common steps of strength each hand is in on each flop, by its average
    end, and how often each class of starting hands gets each step."""
    average = ends @ np.arange(BINS)
    borders = np.quantile(average, np.arange(1, BINS) / BINS)
    steps = np.searchsorted(borders, average).astype(np.uint8)
    chances = np.zeros((CLASSES, BINS))
    high, low = np.tril_indices(49, -1)  # the hands of a flop in order, as places in its deck
    for number, (flop, _) in enumerate(different_flops()):
        deck = np.setdiff1d(np.arange(52), flop)
        classes = preflop[deck[high] * (deck[high] - 1) // 2 + deck[low]]
        np.add.at(chances, (classes, steps[number]), flop_weight(number))
    return steps, (chances / chances.sum(axis=1, keepdims=True)).astype(np.float32)


def similar_flops(some: np.ndarray) -> np.ndarray:
    """For each flop, the one among `some` that is most like it: if possible with as many different
    suits and ranks, and then with ranks close to its own, above all the highest."""
    flops = np.array([flop for flop, _ in different_flops()])
    ranks = np.sort(flops // 4, axis=1)[:, ::-1]
    apart = np.abs(ranks[:, None] - ranks[some]) @ np.array([1.5, 1, 0.7])
    for cards in (flops % 4, ranks):
        different = np.array([len(set(row)) for row in cards.tolist()])
        apart += 20 * (different[:, None] != different[some])
    similar = some[apart.argmin(axis=1)]
    similar[some] = some
    return similar

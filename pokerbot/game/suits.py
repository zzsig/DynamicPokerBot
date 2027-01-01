"""Boards that differ only by the names of their suits, which the trained strategies treat as one.

The cards here are numbers, as in `cards.CARD`. The order of the boards, the suits and the hands is
the one of the strategies' files.
"""

from functools import lru_cache
from itertools import combinations, permutations

from pokerbot.game.cards import CARD
from pokerbot.game.table import STREETS

SUIT_ORDERS = tuple(permutations(range(4)))


def rename(card: int, suits) -> int:
    return card // 4 * 4 + suits[card % 4]


@lru_cache(maxsize=1)
def different_flops() -> tuple:
    """Each different flop, highest card first, with the suit changes that leave it the same."""
    result = []
    for low, middle, high in combinations(range(52), 3):
        flop = (high, middle, low)
        versions = [tuple(sorted((rename(card, suits) for card in flop), reverse=True))
                    for suits in SUIT_ORDERS]
        if flop == min(versions):
            same = [suits for suits, version in zip(SUIT_ORDERS, versions) if version == flop]
            result.append((flop, same))
    return tuple(sorted(result))


def _add_card(boards):
    for board, same in boards:
        for card in range(52):
            if card not in board and card == min(rename(card, suits) for suits in same):
                yield board + (card,), [s for s in same if rename(card, s) == card]


def different_boards(street: str):
    """Every different board of a street, in the trainer's order."""
    boards = different_flops()
    for _ in range(STREETS.index(street) - 1):
        boards = _add_card(boards)
    return (board for board, _ in boards)


@lru_cache(maxsize=3)
def board_numbers(street: str) -> dict:
    return {board: number for number, board in enumerate(different_boards(street))}


@lru_cache(maxsize=1024)
def find_board(board: tuple[str, ...]) -> tuple[int, tuple]:
    """The trainer's number for a board, and the suit change that turns ours into theirs."""
    numbers = board_numbers(STREETS[len(board) - 2])
    cards = [CARD[card] for card in board]
    for suits in SUIT_ORDERS:
        renamed = [rename(card, suits) for card in cards]
        found = numbers.get((*sorted(renamed[:3], reverse=True), *renamed[3:]))
        if found is not None:
            return found, suits
    raise ValueError(f"{board} is not a board")


def hand_number(hole, board=()) -> int:
    """Position of a hand (card numbers) among all hands that avoid the board."""
    high, low = max(hole), min(hole)
    high -= sum(card < high for card in board)
    low -= sum(card < low for card in board)
    return high * (high - 1) // 2 + low


def flop_weight(flop: int) -> int:
    """How many real flops this one of the `different_flops` stands for."""
    return len(SUIT_ORDERS) // len(different_flops()[flop][1])

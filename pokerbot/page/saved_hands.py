"""The file with the hands that were played on the page."""

import json
from pathlib import Path

from pokerbot.game.table import STACK, Action, Hand, PlayerActed
from pokerbot.shared.cli import add_line, read_lines

# With this many chips in the game, no hand is played for more than the strategy was made for.
MOST_CHIPS = 2 * STACK


def save_hand(file: Path, hand: Hand, chips: tuple[int, int]) -> None:
    actions = [[event.action.kind, event.action.raise_to] for event in hand.history
               if isinstance(event, PlayerActed)]
    deck = [*hand.holes[0], *hand.holes[1], *hand.runout]
    add_line(file, {"button": hand.button, "deck": deck, "actions": actions, "chips": chips})


def read_hands(file: Path) -> list[tuple[Hand | None, tuple[int, int] | None]]:
    """The saved hands, each with the chips that both players had before it.

    The chips are None in hands from before there were games. Where you asked for a new game, there
    are chips but no hand.
    """
    hands = []
    for number, line in enumerate(read_lines(file), 1):
        try:
            hands.append(replay(json.loads(line)))
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"Line {number} of {file} is damaged. Remove that line, or move the "
                             "file away to start over") from error
    return hands


def replay(saved: dict) -> tuple[Hand | None, tuple[int, int] | None]:
    if "new_game" in saved:
        return None, check_chips(saved["new_game"])
    chips = check_chips(saved["chips"]) if "chips" in saved else None
    hand = Hand(saved["deck"], saved["button"], min(chips) if chips else STACK)
    for kind, raise_to in saved["actions"]:
        hand.act(Action(kind, raise_to))
    if not hand.finished:
        raise ValueError("The hand stops halfway")
    return hand, chips


def check_chips(saved) -> tuple[int, int]:
    you, bot = saved
    if type(you) is not int or type(bot) is not int or min(you, bot) < 1 or you + bot > MOST_CHIPS:
        raise ValueError("The chips make no sense")
    return you, bot

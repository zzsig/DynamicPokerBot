"""Take the luck of the board cards out of a finished hand.

Each time cards come, this compares the average showdown result of the two hands before and after
them. The difference, times the chips at stake, is luck: before the cards were dealt, its average
over all the cards that could come was zero. So taking it out does not change anyone's average
result, however either player bets. It only makes results swing less.

Before an all-in is dealt out nobody can act any more, so exactly the chips at stake count. With
betting still to come a good card also wins later bets, so the difference counts more than once.
Those weights were fitted on 48,000 hands of the baseline against four practice opponents. Other
weights would remove less luck, but they would not make the result unfair.

What stays in is luck too: which cards each player was dealt, and what the bot picked where it
mixes its play.
"""

from random import Random

from pokerbot.game.public import walk
from pokerbot.game.table import BoardDealt, Hand
from pokerbot.measuring.match import average_result

WEIGHTS = {"flop": 2.0, "turn": 1.6, "river": 1.5}
# Tried before the flop, where there are too many to try them all. The estimate is off by about
# 2% of the chips at stake, as often too high as too low.
BOARDS = 2000


def board_luck(hand: Hand) -> float:
    """The chips that the board cards of a finished hand were worth to seat 0.

    It depends on both players' cards, so it must not be shown during the hand.
    """
    if not hand.finished:
        raise ValueError("The hand is not over")
    luck, before = 0.0, None
    for state, event in walk(hand.history, hand.button, hand.stack):
        if isinstance(event, BoardDealt):
            stake = min(state.paid)
            if before is None:
                before = _average(hand, state.board)
            after = _average(hand, state.board + event.cards)
            luck += (after - before) * stake * (1 if stake == hand.stack else WEIGHTS[event.street])
            before = after
    return luck


def _average(hand: Hand, board) -> float:
    # The seed leaves out the cards to come: an estimate that knew them would not be fair.
    return average_result(hand.holes, board, Random(repr((hand.holes, board))), BOARDS)

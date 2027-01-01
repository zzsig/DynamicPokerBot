"""Play whole games, in which chips carry over until one player has them all.

`python -m pokerbot.games` lets the bot play such games against the scripted opponents. Between
players who are equally good, the chance of winning a game is the share of the chips a player starts
with. The adapting bot is one player for a whole session of games and keeps what it has learned.
"""

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

from pokerbot.adapting.adaptive import AdaptSettings, AdaptiveBot
from pokerbot.adapting.calibrate import load_prior
from pokerbot.game.boards import warm_up
from pokerbot.game.cards import DECK
from pokerbot.game.public import record_hand
from pokerbot.game.table import BIG_BLIND, STACK, Hand
from pokerbot.measuring.match import play_hand
from pokerbot.opponents.scripted import OPPONENTS
from pokerbot.shared.cli import (
    add_strategy_options, check_file, commit, make_strategy, strategy_details, strategy_label,
)
from pokerbot.shared.parallel import run_parallel
from pokerbot.strategies.bot import GtoBot

# Two players who never risk anything could go on for ever, so a game stops here.
MOST_HANDS = 20_000


@dataclass(frozen=True, slots=True)
class Game:
    share: float  # of all chips, that the bot has at the end: 1 or 0 unless the game was stopped
    stacks: tuple[int, ...]  # the chips that could be lost in each hand


def play_game(bot, opponent, chips: tuple[int, int], name: str) -> Game:
    """One game. `chips` is what the bot and the opponent start with, and `name` seeds it."""
    chips, stacks = list(chips), []
    first = Random(f"button-{name}").randrange(2)
    while all(chips) and len(stacks) < MOST_HANDS:
        number = len(stacks)
        deck = Random(f"game-{name}-{number}").sample(DECK, 9)
        hand = Hand(deck, (first + number) % 2, min(chips))
        stacks.append(hand.stack)
        rngs = [Random(f"{who}-{name}-{number}") for who in ("bot", "opponent")]
        # The average over the board cards would leave parts of chips, so the real result counts.
        play_hand(hand, (bot, opponent), rngs)
        won = hand.winnings()[0]
        chips = [chips[0] + won, chips[1] - won]
        if hasattr(bot, "hand_over"):
            bot.hand_over(record_hand(hand, 0))
    return Game(chips[0] / sum(chips), tuple(stacks))


def play_session(make_bot, make_opponent, chips, games: int, seed: int, index: int) -> list[Game]:
    bot, opponent = make_bot(), make_opponent()
    return [play_game(bot, opponent, chips, f"{seed}-{index}-{number}") for number in range(games)]


def summarize(sessions: list[list[Game]]) -> dict:
    """The share of games won with its 95% range, and how long the games were."""
    # A session's games share one learning bot, so only whole sessions are independent.
    shares = [sum(game.share for game in games) / len(games) for games in sessions]
    mean = math.fsum(shares) / len(shares)
    variance = math.fsum((share - mean) ** 2 for share in shares) / (len(shares) - 1)
    lengths = sorted(len(game.stacks) for games in sessions for game in games)
    return {"won": mean, "margin_95": 1.96 * math.sqrt(variance / len(shares)),
            "games": len(lengths), "median_hands": lengths[len(lengths) // 2],
            "longest": lengths[-1]}


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Play whole games against scripted opponents.")
    parser.add_argument("--opponent", choices=[*OPPONENTS, "itself", "all"], default="all")
    parser.add_argument("--stacks", type=int, nargs=2, default=(100, 100),
                        metavar=("BOT", "OPPONENT"), help="in big blinds, at most 200 together")
    parser.add_argument("--sessions", type=int, default=100)
    parser.add_argument("--games", type=int, default=1, help="games in each session")
    parser.add_argument("--adapt", action="store_true",
                        help="use the bot that adapts to its opponent")
    parser.add_argument("--seed", type=int, default=1)
    add_strategy_options(parser)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--save", type=Path, metavar="FILE", help="also save the results as JSON")
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    chips = tuple(size * BIG_BLIND for size in args.stacks)
    if min(chips) <= 0 or sum(chips) > 2 * STACK:
        parser.error("--stacks must be above zero, and at most 200 together")
    if args.sessions < 2 or args.games < 1:
        parser.error("this needs at least two sessions of at least one game")
    if args.save:
        check_file(args.save)
    strategy = make_strategy(args)
    if args.adapt:
        prior = load_prior(strategy, strategy_label(args))
        warm_up()

    def make_bot():
        return AdaptiveBot.fresh(strategy, prior) if args.adapt else GtoBot(strategy)

    record = {"seed": args.seed, "stacks": args.stacks, **strategy_details(args),
              "adapt": args.adapt, "commit": commit(), "opponents": {}}
    if args.adapt:
        record["adapt_settings"] = asdict(AdaptSettings())
    print(f"An equally good player would win {chips[0] / sum(chips):.0%} of the games.")
    opponents = OPPONENTS | {"itself": lambda: GtoBot(strategy)}
    for name in opponents if args.opponent == "all" else [args.opponent]:
        make_opponent = opponents[name]
        sessions = run_parallel(
            lambda i: play_session(make_bot, make_opponent, chips, args.games, args.seed, i),
            args.sessions, args.workers)
        found = summarize(sessions)
        print(f"{name:17}won {found['won']:.1%} ± {found['margin_95']:.1%} of {found['games']:,} "
              f"games, half of them within {found['median_hands']:,} hands", flush=True)
        record["opponents"][name] = {
            **found, "share_by_game": [[game.share for game in games] for games in sessions]}
    if args.save:
        args.save.write_text(json.dumps(record) + "\n")

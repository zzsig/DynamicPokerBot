"""Command line: `python -m pokerbot match`, `attack` or `watch`."""

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from random import Random

import numpy as np

from pokerbot.adaptive import AdaptiveBot, AdaptSettings
from pokerbot.attack import Attacker, measure
from pokerbot.boards import warm_up
from pokerbot.calibrate import load_prior
from pokerbot.cli import (
    add_strategy_options, check_folder, commit, make_strategy, strategy_details, strategy_label)
from pokerbot.match import play_match, run_parallel
from pokerbot.mislead import HABITS, Attack
from pokerbot.opponents import OPPONENTS, GtoBot
from pokerbot.sessions import play_session, record_hand, summary
from pokerbot.strategy import GtoStrategy
from pokerbot.stacks import AnyStack
from pokerbot.table import BIG_BLIND, STACK, STREETS, Hand, PlayerActed

# "published" is the strategy that the bot played before ours, and "original" is the same without
# the bot's rules for its gaps, where it then plays at random. Both need their own download, so they
# are only played when asked for by name.
OPPONENT_NAMES = [*OPPONENTS, "itself", "published", "original"]


def describe_sources(sources: Counter) -> str:
    """The share of decisions that did not come straight from the stored strategy."""
    parts = []
    for street in STREETS:
        total = sum(n for (s, _), n in sources.items() if s == street)
        shares = [f"{source} {n / total:.1%}" for (s, source), n in sorted(sources.items())
                  if s == street and source != "exact"]
        if shares:
            parts.append(f"{street}: {', '.join(shares)}")
    return "; ".join(parts) or "every decision had its own row"


def save(args, strategy, name: str, **details) -> None:
    """Keep the raw results, so that anyone can work out the numbers again."""
    if args.save is None:
        return
    record = {"name": name, "seed": args.seed, **strategy_details(args), "adapt": args.adapt,
              "stack": args.stack, "commit": commit(), "strategy_sha256": strategy.checksums(),
              **details}
    if args.adapt:
        record["adapt_settings"] = asdict(AdaptSettings())
    adapt = "-adapt" if args.adapt else ""
    if args.stack * BIG_BLIND != STACK:
        name += f"-{args.stack}-blinds"
    (args.save / f"{name}-{strategy_label(args)}{adapt}-seed-{args.seed}.json").write_text(
        json.dumps(record) + "\n")


def numbers(result) -> dict:
    return {"big_blinds_per_100": result.rate, "margin_95": result.margin, "hands": result.hands}


def make_opponent(name: str, strategy):
    if name == "itself":
        return GtoBot(strategy)
    if name == "published":
        return GtoBot(AnyStack(GtoStrategy()))
    if name == "original":
        return GtoBot(AnyStack(GtoStrategy(gaps="uniform")))
    return OPPONENTS[name]()


def make_prior(args, strategy):
    return load_prior(strategy, strategy_label(args, solve=False))


def session_count(args) -> int:
    """Two copies of the bot play each session, one for each side of its deals."""
    return args.hands // (2 * args.session)


def match(args):
    names = [*OPPONENTS, "itself"] if args.opponent == "all" else [args.opponent]
    strategy = make_strategy(args)
    prior = make_prior(args, strategy) if args.adapt else None
    if args.adapt:
        warm_up()
    # Made before playing, so that a missing strategy is noticed at once.
    opponents = {name: make_opponent(name, strategy) for name in names}
    for name, opponent in opponents.items():
        if args.adapt:
            result, sources, raw = adapting_match(args, strategy, prior, opponent)
        else:
            played = play_match(GtoBot(strategy), opponent, args.hands // 2, args.seed,
                                args.workers, args.stack * BIG_BLIND)
            result, sources = played.result, played.sources
            raw = {"chips_per_hand_by_pair": played.samples}
        print(f"{name:17}{result}\n{'':17}{describe_sources(sources)}", flush=True)
        counts = {f"{street} {source}": n for (street, source), n in sources.items()}
        save(args, strategy, f"match-{name}", **numbers(result), sources=counts, **raw)


def adapting_match(args, strategy, prior, opponent):
    """The bot meets the opponent afresh in every session, and learns from hand to hand."""
    def job(index):
        bots = []

        def make_bot():
            bots.append(AdaptiveBot.fresh(strategy, prior))
            return bots[-1]

        # The scripted opponents remember nothing, so one can play every session.
        winnings = play_session(make_bot, lambda: opponent, args.session, args.seed, index)
        return winnings, sum((bot.sources for bot in bots), Counter())

    played = run_parallel(job, session_count(args), args.workers)
    winnings = np.array([row for row, _ in played])
    raw = {"session": args.session, "chips_per_hand_by_session": winnings.mean(axis=1).tolist()}
    return summary(winnings), sum((counts for _, counts in played), Counter()), raw


def attack(args):
    strategy = make_strategy(args)
    sizes = "-unknown-sizes" if args.unknown_sizes else ""
    name = f"attack-from-{args.first_street}{sizes}"
    if args.adapt:
        attack_adapting(args, strategy, name)
        return
    attacker = Attacker(strategy, args.first_street, args.unknown_sizes)
    result, samples = measure(attacker, args.hands, args.seed, args.workers,
                              args.stack * BIG_BLIND)
    save(args, strategy, name, **numbers(result), chips_per_hand_by_pair=samples)
    if result.rate > 0:
        print(f"The attacker wins {result}. The bot can lose at least about this much.")
    else:
        print(f"The attacker found no way to win: {result}. Another attack still might.")


def attack_adapting(args, strategy, name):
    """Attack the adapting bot and the baseline on the same cards, with each false habit."""
    prior = make_prior(args, strategy)
    warm_up()
    for habit in args.mislead or HABITS:
        plan = Attack(strategy, prior, habit, args.session, args.mislead_hands,
                      args.first_street, args.unknown_sizes, args.seed)
        played = run_parallel(lambda i: [plan.session(adapting, i) for adapting in (False, True)],
                              session_count(args), args.workers)
        baseline, adapting = np.array(played).transpose(1, 0, 2)
        print(plan.describe(baseline, adapting), flush=True)
        save(args, strategy, f"{name}-misled-{habit}", session=args.session,
             misleading_deals=plan.misleading,
             attacker_chips_by_session_and_deal={"baseline": baseline.tolist(),
                                                 "adapting": adapting.tolist()})


def watch(args):
    strategy = make_strategy(args)
    bot = (AdaptiveBot.fresh(strategy, make_prior(args, strategy)) if args.adapt
           else GtoBot(strategy))
    opponent = make_opponent(args.opponent, strategy)
    rng = Random(args.seed)
    names = ("Bot", "Opponent")
    for number in range(args.hands):
        hand = Hand.deal(rng, button=number % 2)
        for player in (bot, opponent):
            player.new_hand()
        while not hand.finished:
            hand.act((bot, opponent)[hand.actor].act(hand.view(), rng))
        print(f"\nHand {number + 1}. Bot has {' '.join(hand.holes[0])}, opponent has "
              f"{' '.join(hand.holes[1])}. {names[hand.button]} has the button.")
        for event in hand.history:
            if isinstance(event, PlayerActed):
                print(f"  {names[event.seat]}: {event.action}")
            else:
                print(f"  {event.street.capitalize()}: {' '.join(event.cards)}")
        print(f"  Bot's result: {hand.winnings()[0]:+} chips")
        if args.adapt:
            bot.hand_over(record_hand(hand, 0))
            print(f"  Bot's trust in what it has learned: {bot.model.trust:.0%}")
            likeliest, chance = next(iter(bot.model.models["types"].likely().items()))
            print(f"  Opponent looks like a player who {likeliest} ({chance:.0%} likely)")


def main():
    parser = argparse.ArgumentParser(prog="pokerbot", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def command(name, function, help, hands):
        sub = commands.add_parser(name, help=help)
        sub.set_defaults(function=function)
        sub.add_argument("--hands", type=int, default=hands)
        sub.add_argument("--seed", type=int, default=1, help="the same seed repeats the result")
        add_strategy_options(sub)
        sub.add_argument("--adapt", action="store_true",
                         help="use the bot that adapts to its opponent")
        return sub

    sub = command("match", match, "play the bot against scripted opponents", 20_000)
    sub.add_argument("--opponent", choices=[*OPPONENT_NAMES, "all"], default="all")
    sub = command("attack", attack, "measure how much the bot can lose", 2_000)
    sub.add_argument("--first-street", choices=STREETS, default="preflop",
                     help="the attacker only checks and calls before this street")
    sub.add_argument("--unknown-sizes", action="store_true",
                     help="also attack with bet sizes the strategy was not trained on (slow)")
    sub.add_argument("--mislead", choices=HABITS, action="append",
                     help="with --adapt: the false habit to show first; may be repeated, and "
                          "every one is tried by default")
    sub.add_argument("--mislead-hands", type=int, default=75, metavar="HANDS",
                     help="with --adapt: how much of each session shows the false habit")
    sub = command("watch", watch, "print hands as they are played", 3)
    sub.add_argument("--opponent", choices=OPPONENT_NAMES, default="itself")

    for name in ("match", "attack"):
        sub = commands.choices[name]
        sub.add_argument("--session", type=int, default=500, metavar="HANDS",
                         help="with --adapt: hands until the bot forgets and starts again")
        sub.add_argument("--stack", type=int, default=STACK // BIG_BLIND, metavar="BLINDS",
                         help="what both players start each hand with, in big blinds")
        sub.add_argument("--workers", type=int, default=os.cpu_count())
        sub.add_argument("--save", type=Path, metavar="FOLDER",
                         help="also save the raw results as JSON")

    args = parser.parse_args()
    smallest = 1 if args.function is watch else 4
    if args.hands < smallest:
        parser.error(f"--hands must be at least {smallest}")
    if args.function is not watch:
        if not 1 <= args.stack <= STACK // BIG_BLIND:
            parser.error(f"--stack must be from 1 to {STACK // BIG_BLIND}")
        if args.adapt and args.stack * BIG_BLIND != STACK:
            parser.error("--stack cannot be combined with --adapt")
    if args.function is attack and args.mislead and not args.adapt:
        parser.error("--mislead needs --adapt")
    if args.function is attack and args.adapt and not 0 < args.mislead_hands < args.session:
        parser.error("--mislead-hands must leave part of the --session for the attack")
    if args.function is not watch:
        if args.adapt and (args.session < 2 or session_count(args) < 2):
            parser.error("--adapt needs at least two sessions, and each session takes twice "
                         f"--session hands: here --hands must be at least {4 * args.session}")
        if args.save:
            check_folder(args.save)
    args.function(args)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:  # it says what to run first
        sys.exit(str(error))

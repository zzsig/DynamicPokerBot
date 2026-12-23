"""Command line: `python -m pokerbot match`, `attack` or `watch`."""

import argparse
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from random import Random

from pokerbot.attack import Attacker, measure
from pokerbot.match import play_match
from pokerbot.opponents import OPPONENTS, GtoBot
from pokerbot.search import SearchStrategy
from pokerbot.strategy import GAPS, THIN_RAISES, GtoStrategy
from pokerbot.table import STREETS, Hand, PlayerActed
from pokerbot.trained import TrainedStrategy

# "original" is the strategy exactly as published: random play in its gaps, with all its raises.
# "default-bot" is the bot with default options, to compare other options or a strategy we trained
# ourselves with.
OPPONENT_NAMES = [*OPPONENTS, "itself", "default-bot", "original"]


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


def save(args, strategy, name: str, result, samples: list[float], **extra) -> None:
    """Keep the raw results, so that anyone can work out the numbers again."""
    if args.save is None:
        return
    folder = Path(__file__).resolve().parent.parent
    commit = subprocess.run(["git", "-C", folder, "describe", "--always", "--dirty"],
                            capture_output=True, text=True).stdout.strip()
    if args.trained:
        label, options = f"trained-{args.trained.resolve().name}", {"trained": str(args.trained)}
    else:
        label = f"{args.gaps}-{args.thin_raises}"
        options = {"gaps": args.gaps, "thin_raises": args.thin_raises}
    if args.solve:
        label += "-solve"
    record = {"name": name, "seed": args.seed, **options, "solve": args.solve,
              "commit": commit or None,
              "strategy_sha256": strategy.checksums(), "big_blinds_per_100": result.rate,
              "margin_95": result.margin, "hands": result.hands, **extra,
              "chips_per_hand_by_pair": samples}
    args.save.mkdir(parents=True, exist_ok=True)
    (args.save / f"{name}-{label}-seed-{args.seed}.json").write_text(json.dumps(record) + "\n")


def make_strategy(args) -> GtoStrategy | TrainedStrategy | SearchStrategy:
    if args.trained:
        strategy = TrainedStrategy(args.trained)
    else:
        strategy = GtoStrategy(gaps=args.gaps, thin_raises=args.thin_raises)
    return SearchStrategy(strategy) if args.solve else strategy


def make_opponent(name: str, bot: GtoBot):
    if name == "itself":
        return GtoBot(bot.strategy)
    if name == "default-bot":
        return GtoBot(GtoStrategy())
    if name == "original":
        return GtoBot(GtoStrategy(gaps="uniform"))
    return OPPONENTS[name]()


def match(args):
    names = OPPONENT_NAMES if args.opponent == "all" else [args.opponent]
    for name in names:
        bot = GtoBot(make_strategy(args))
        opponent = make_opponent(name, bot)
        played = play_match(bot, opponent, args.hands // 2, args.seed, args.workers)
        print(f"{name:17}{played.result}\n{'':17}{describe_sources(played.sources)}", flush=True)
        counts = {f"{street} {source}": n for (street, source), n in played.sources.items()}
        save(args, bot.strategy, f"match-{name}", played.result, played.samples, sources=counts)


def attack(args):
    attacker = Attacker(make_strategy(args), args.first_street, args.unknown_sizes)
    result, samples = measure(attacker, args.hands, args.seed, args.workers)
    sizes = "-unknown-sizes" if args.unknown_sizes else ""
    save(args, attacker.strategy, f"attack-from-{args.first_street}{sizes}", result, samples)
    print(f"The attacker wins {result}. The bot can lose at least about this much.")


def watch(args):
    bot = GtoBot(make_strategy(args))
    opponent = make_opponent(args.opponent, bot)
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


def main():
    parser = argparse.ArgumentParser(prog="pokerbot", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def command(name, function, help, hands):
        sub = commands.add_parser(name, help=help)
        sub.set_defaults(function=function)
        sub.add_argument("--hands", type=int, default=hands)
        sub.add_argument("--seed", type=int, default=1, help="the same seed repeats the result")
        sub.add_argument("--gaps", choices=GAPS, default="nearest",
                         help="what to do in situations the strategy does not cover")
        sub.add_argument("--thin-raises", choices=THIN_RAISES, default="keep",
                         help="how to raise over a bet in situations with little training")
        sub.add_argument("--trained", type=Path, metavar="FOLDER",
                         help="play a strategy we trained ourselves instead (see pokerbot/trained.py)")
        sub.add_argument("--solve", action="store_true",
                         help="work out the turn and river while playing (seconds per hand)")
        return sub

    sub = command("match", match, "play the bot against scripted opponents", 20_000)
    sub.add_argument("--opponent", choices=[*OPPONENT_NAMES, "all"], default="all")
    sub.add_argument("--workers", type=int, default=os.cpu_count())
    sub = command("attack", attack, "measure how much the bot can lose", 2_000)
    sub.add_argument("--first-street", choices=STREETS, default="preflop",
                     help="the attacker only checks and calls before this street")
    sub.add_argument("--unknown-sizes", action="store_true",
                     help="also attack with bet sizes the strategy was not trained on (slow)")
    sub.add_argument("--workers", type=int, default=os.cpu_count())
    sub = command("watch", watch, "print hands as they are played", 3)
    sub.add_argument("--opponent", choices=OPPONENT_NAMES, default="itself")

    for name in ("match", "attack"):
        commands.choices[name].add_argument(
            "--save", type=Path, metavar="FOLDER", help="also save every pair's result as JSON")

    args = parser.parse_args()
    smallest = 1 if args.function is watch else 4
    if args.hands < smallest:
        parser.error(f"--hands must be at least {smallest}")
    if args.trained and (args.gaps, args.thin_raises) != ("nearest", "keep"):
        parser.error("--gaps and --thin-raises only work with the published strategy")
    args.function(args)


if __name__ == "__main__":
    main()

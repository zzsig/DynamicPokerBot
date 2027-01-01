"""The bot's main score: what it wins from weak players in the first 50, 100 and 300 hands.

`python -m pokerbot.score` plays the bot with and without adapting against every kind of player in
`weak.PRACTICE`. In each session both start knowing nothing and meet a new person of that kind, the
same person with the same cards for both, so their difference is what adapting wins.

To compare two versions of the bot, save each with `--save`, using the same seed, and then run
`python -m pokerbot.score --report NEW.json --over OLD.json`.

`--set casual` plays the usual casual player, who makes no mistake much more than others do. Few
  people are like the practice kinds, so this says more about whom the bot will mostly meet.

`--set extreme` plays eight real people whose habits are unusual in many ways, and not in one as
  those of the practice kinds are. They are for practice too: see `weak_extreme`.

`--set final` plays the kinds in `weak_final` instead. They are for one last test of a finished
change: the bot must never be tuned on them, so they are only called final-49, final-50 and so on.

`--reachable HANDS` shows how much there is to win: what someone wins who knows every person's exact
habits from the first hand (see `attack`). That is not perfect play, so even more may be possible.

As in `sessions`, two separate copies of the bot play each session, one for each side of every deal,
and the 95% ranges are worked out over sessions.
"""

import argparse
import hashlib
import io
import json
import os
import re
import tokenize
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from pokerbot.adapting.adaptive import AdaptSettings, AdaptiveBot
from pokerbot.adapting.beliefs import LearningSettings
from pokerbot.adapting.calibrate import load_prior
from pokerbot.game.boards import warm_up
from pokerbot.game.table import BIG_BLIND, STACK
from pokerbot.measuring.attack import Attacker, attack_hand
from pokerbot.measuring.match import summarize
from pokerbot.measuring.sessions import play_session, summary
from pokerbot.opponents import weak, weak_extreme, weak_final
from pokerbot.opponents.weak import KnownPerson
from pokerbot.shared.cli import (
    add_stack_option, add_strategy_options, check_file, commit, make_strategy, strategy_details,
    strategy_label,
)
from pokerbot.shared.parallel import run_parallel
from pokerbot.strategies.bot import GtoBot

SETS = {"practice": weak.PRACTICE, "casual": {"casual": weak.Kind(weak.AVERAGE)},
        "extreme": weak_extreme.EXTREME, "final": weak_final.FINAL}
BOTS = ("baseline", "adapting")
WINDOWS = (50, 100, 300)  # the score covers the hands from the first up to each of these
BLOCK = 50  # results are kept as an average for every so many deals


def play(bots, kinds: dict, sessions: int, deals: int, seed: int, workers: int = 1,
         stack: int = STACK) -> dict:
    """{player: {bot: chips per hand, one row per session and one column per block of deals}}.

    `bots` says how to make each bot, and `kinds` holds a `weak.Kind` for each player's name.
    """
    jobs = [(name, index) for index in range(sessions) for name in kinds]

    def job(number):
        name, index = jobs[number]
        rows = [play_session(make, lambda: kinds[name].meet(f"{name}-{seed}-{index}"), deals, seed,
                             index, stack) for make in bots.values()]
        return [row.reshape(-1, BLOCK).mean(axis=1) for row in rows]

    played = dict(zip(jobs, run_parallel(job, len(jobs), workers)))
    return {name: {bot: np.array([played[name, index][row] for index in range(sessions)])
                   for row, bot in enumerate(bots)} for name in kinds}


def windows(chips: np.ndarray) -> list:
    """The win rate over the first 50, 100 and 300 hands, as far as they were played."""
    results = {hands: summary(chips[:, :hands // BLOCK]) for hands in WINDOWS
               if hands <= chips.shape[1] * BLOCK}
    # Two copies of the bot play each deal of a session.
    return [replace(result, hands=2 * hands * len(chips)) for hands, result in results.items()]


def report(results: dict) -> str:
    """Big blinds per 100 hands for every player, and their average with equal weight.

    With two bots it also shows whether the gain is more than one player's: the average without the
    player that brings the most, and from how many players the second bot clearly wins more or less.
    """
    bots, names = list(next(iter(results.values()))), list(results)
    if len(names) > 1:
        # All players of a session share its cards, so a session stays the unit.
        results = results | {f"average of {len(names)}": average(results, names)}
    count = len(windows(results[names[0]][bots[0]]))
    lines = [f"{'bb/100 in the first':24}" + "".join(f"{hands:>8} hands  " for hands in
                                                    WINDOWS[:count])]
    gain = f"{bots[-1]} over {bots[0]}"
    for name, played in results.items():
        rows = dict(played)
        if len(bots) == 2:
            rows[gain] = gained(played)
        lines += [name, *(_row(row, chips) for row, chips in rows.items())]
    if len(bots) == 2 and len(names) > 2:
        most = max(names, key=lambda name: gained(results[name]).mean())
        others = average(results, [name for name in names if name != most])
        lines += [f"average without {most}", _row(gain, gained(others)),
                  f"players of {len(names)} that {bots[1]} wins"]
        parts = [windows(gained(results[name])) for name in names]
        for label, sign in (("clearly more from", 1), ("clearly less from", -1)):
            lines.append(f"  {label:22}" + "".join(
                f"{sum(sign * part[i].rate > part[i].margin for part in parts):8d}{'':8}"
                for i in range(count)).rstrip())
    return "\n".join(lines)


def average(results: dict, names: list) -> dict:
    return {bot: np.mean([results[name][bot] for name in names], axis=0)
            for bot in results[names[0]]}


def gained(played: dict) -> np.ndarray:
    """What the second bot won more than the first."""
    first, second = played.values()
    return second - first


def _row(label: str, chips: np.ndarray) -> str:
    return (f"  {label:22}" + "".join(f"{part.rate:+8.1f} ± {part.margin:<5.1f}"
                                      for part in windows(chips))).rstrip()


def reachable(kinds: dict, hands: int, seed: int, workers: int = 1) -> dict:
    """{player: what `attack.Attacker` wins from people of that kind when it knows their habits}."""
    names = list(kinds)

    def job(number):
        # Both hands of a pair, one from each position, meet the same new person.
        pair, name = divmod(number, len(names))
        person = kinds[names[name]].meet(f"{names[name]}-{seed}-{pair}")
        for _ in range(pair % 100 + 1):  # for people who change during a session
            person.new_hand()
        attacker = Attacker(KnownPerson(person))
        return sum(attack_hand(attacker, seed, 2 * pair + side) for side in (0, 1)) / 2

    won = np.reshape(run_parallel(job, hands // 2 * len(names), workers), (-1, len(names)))
    results = {name: summarize(won[:, i].tolist(), 2) for i, name in enumerate(names)}
    if len(names) > 1:  # all players of a pair share its cards
        results[f"average of {len(names)}"] = summarize(won.mean(axis=1).tolist(), 2 * len(names))
    return results


def people_version(name: str) -> str:
    """Changes when the code of a set's players does, because then results cannot be compared."""
    own = {"extreme": weak_extreme, "final": weak_final}.get(name)
    modules = (weak, own) if own else (weak,)
    text = "".join(Path(module.__file__).read_text() for module in modules)
    # Which folder they import from makes no difference, so files from before there were folders
    # still fit.
    text = re.sub(r"^from pokerbot\.\w+\.(\w+) import", r"from pokerbot.\1 import", text,
                  flags=re.M)
    return hashlib.sha256(without_comments(text).encode()).hexdigest()[:16]


def without_comments(code: str) -> str:
    """Python code without its comments and the layout that means nothing."""
    return "".join(token.string for token in tokenize.generate_tokens(io.StringIO(code).readline)
                   if token.type not in (tokenize.COMMENT, tokenize.NL))


def save(path: Path, results: dict, **details) -> None:
    path.write_text(json.dumps({
        "commit": commit(), "people": people_version(details["set"]), **details,
        "chips_per_hand_by_session_and_block": {
            name: {bot: chips.round(4).tolist() for bot, chips in played.items()}
            for name, played in results.items()}}) + "\n")


def load(path: Path) -> tuple[dict, dict]:
    """The results in a file, and everything else that it says about them."""
    details = json.loads(path.read_text())
    results = details.pop("chips_per_hand_by_session_and_block")
    return {name: {bot: np.array(chips) for bot, chips in played.items()}
            for name, played in results.items()}, details


def versions(new: Path, old: Path) -> dict:
    """The adapting bot from two files, ready for `report`."""
    (after, new_details), (before, old_details) = load(new), load(old)
    for key in ("people", "set", "seed", "deals", "sessions", "stack"):
        if new_details.get(key) != old_details.get(key):
            raise ValueError(f"The files differ in {key}, so their hands are not the same")
    if list(after) != list(before):
        raise ValueError("The files have different players")
    return {name: {"old": before[name]["adapting"], "new": after[name]["adapting"]}
            for name in after}


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=SETS, default="practice")
    parser.add_argument("--player", action="append", metavar="NAME",
                        help="play only this player of the set; may be repeated")
    parser.add_argument("--bots", choices=BOTS, nargs="+", default=BOTS)
    parser.add_argument("--sessions", type=int, default=40, help="people met of each kind")
    parser.add_argument("--deals", type=int, choices=WINDOWS, default=WINDOWS[-1],
                        help="hands that each copy of the bot plays in a session")
    add_stack_option(parser)
    parser.add_argument("--seed", type=int, default=1, help="other seeds bring other people too")
    add_strategy_options(parser)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--save", type=Path, metavar="FILE", help="save the results as JSON")
    parser.add_argument("--report", type=Path, metavar="FILE",
                        help="print the results in a saved file and play nothing")
    parser.add_argument("--over", type=Path, metavar="FILE",
                        help="with --report: compare the adapting bot with the one in this file")
    parser.add_argument("--reachable", type=int, metavar="HANDS",
                        help="show how much could be won from each player instead, with this many "
                             "hands each")
    return parser


def check(parser: argparse.ArgumentParser, args) -> None:
    """Refuse options that make no sense together."""
    if args.over and not args.report:
        parser.error("--over needs --report")
    if args.report:
        return
    if args.sessions < 2:
        parser.error("needs at least 2 sessions")
    if args.reachable is not None and args.stack != STACK // BIG_BLIND:
        parser.error("--reachable is only for the full stack")
    if not set(args.player or ()) <= set(SETS[args.set]):
        parser.error(f"--player must be one of {', '.join(SETS[args.set])}")
    if args.reachable is not None and args.reachable < 4:
        parser.error("--reachable needs at least 4 hands")


def main():
    parser = make_parser()
    args = parser.parse_args()
    check(parser, args)
    if args.report:
        print(report(versions(args.report, args.over) if args.over else load(args.report)[0]))
        return
    kinds = {name: SETS[args.set][name] for name in args.player or SETS[args.set]}
    if args.reachable is not None:
        for name, result in reachable(kinds, args.reachable, args.seed, args.workers).items():
            print(f"{name:14}{result}")
        return
    if args.save:
        check_file(args.save)
    strategy = make_strategy(args)
    prior = load_prior(strategy, strategy_label(args))
    warm_up()
    makers = {"baseline": lambda: GtoBot(strategy),
              "adapting": lambda: AdaptiveBot.fresh(strategy, prior)}
    results = play({bot: makers[bot] for bot in BOTS if bot in args.bots}, kinds, args.sessions,
                   args.deals, args.seed, args.workers, args.stack * BIG_BLIND)
    print(report(results))
    if args.save:
        save(args.save, results, set=args.set, seed=args.seed, deals=args.deals,
             sessions=args.sessions, stack=args.stack * BIG_BLIND,
             strategy_sha256=strategy.checksums(), adapt_settings=asdict(AdaptSettings()),
             learning_settings=asdict(LearningSettings()), **strategy_details(args))

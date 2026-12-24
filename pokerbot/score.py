"""The bot's main score: what it wins from weak players in the first 50, 100 and 300 hands.

`python -m pokerbot.score` plays the bot with and without adapting against every kind of player in
`weak.PRACTICE`. In each session both start knowing nothing and meet a new person of that kind, the
same person with the same cards for both, so their difference is what adapting wins.

To compare two versions of the bot, save each with `--save`, using the same seed, and then run
`python -m pokerbot.score --report NEW.json --over OLD.json`.

`--set final` plays the kinds in `weak_final` instead. They are for one last test of a finished
change: the bot must never be tuned on them, so they are only called final-1, final-2 and so on.

As in `sessions`, two separate copies of the bot play each session, one for each side of every deal,
and the 95% ranges are worked out over sessions.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from pokerbot import weak, weak_final
from pokerbot.adaptive import AdaptiveBot
from pokerbot.boards import warm_up
from pokerbot.calibrate import load_prior
from pokerbot.cli import (
    add_strategy_options, check_file, commit, make_strategy, strategy_details, strategy_label)
from pokerbot.match import run_parallel
from pokerbot.opponents import GtoBot
from pokerbot.sessions import play_session, summary

SETS = {"practice": weak.PRACTICE, "final": weak_final.FINAL}
BOTS = ("baseline", "adapting")
WINDOWS = (50, 100, 300)  # the score covers the hands from the first up to each of these
BLOCK = 50  # results are kept as an average for every so many deals


def play(bots, kinds: dict, sessions: int, deals: int, seed: int, workers: int = 1) -> dict:
    """{player: {bot: chips per hand, one row per session and one column per block of deals}}.

    `bots` says how to make each bot, and `kinds` holds a `weak.Kind` for each player's name.
    """
    jobs = [(name, index) for index in range(sessions) for name in kinds]

    def job(number):
        name, index = jobs[number]
        rows = [play_session(make, lambda: kinds[name].meet(f"{name}-{seed}-{index}"), deals, seed,
                             index) for make in bots.values()]
        return [row.reshape(-1, BLOCK).mean(axis=1) for row in rows]

    played = dict(zip(jobs, run_parallel(job, len(jobs), workers)))
    return {name: {bot: np.array([played[name, index][row] for index in range(sessions)])
                   for row, bot in enumerate(bots)} for name in kinds}


def windows(chips: np.ndarray) -> list:
    """The win rate over the first 50, 100 and 300 hands, as far as they were played."""
    return [summary(chips[:, :hands // BLOCK]) for hands in WINDOWS
            if hands <= chips.shape[1] * BLOCK]


def report(results: dict) -> str:
    """Big blinds per 100 hands for every player, and their average with equal weight."""
    bots = list(next(iter(results.values())))
    if len(results) > 1:
        # All players of a session share its cards, so a session stays the unit.
        results = results | {f"average of {len(results)}": {
            bot: np.mean([played[bot] for played in results.values()], axis=0) for bot in bots}}
    count = len(windows(results[next(iter(results))][bots[0]]))
    lines = [f"{'bb/100 in the first':24}" + "".join(f"{hands:>8} hands  " for hands in
                                                    WINDOWS[:count])]
    for name, played in results.items():
        rows = dict(played)
        if len(bots) == 2:
            rows[f"{bots[1]} over {bots[0]}"] = played[bots[1]] - played[bots[0]]
        lines.append(name)
        lines += [f"  {row:22}" + "".join(f"{part.rate:+8.1f} ± {part.margin:<5.1f}"
                                          for part in windows(chips)).rstrip()
                  for row, chips in rows.items()]
    return "\n".join(lines)


def people_version(name: str) -> str:
    """Changes when the players of a set do, because then results cannot be compared."""
    modules = (weak, weak_final) if name == "final" else (weak,)
    code = b"".join(Path(module.__file__).read_bytes() for module in modules)
    return hashlib.sha256(code).hexdigest()[:16]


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
    for key in ("people", "set", "seed", "deals", "sessions"):
        if new_details[key] != old_details[key]:
            raise ValueError(f"The files differ in {key}, so their hands are not the same")
    if list(after) != list(before):
        raise ValueError("The files have different players")
    return {name: {"old": before[name]["adapting"], "new": after[name]["adapting"]}
            for name in after}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", choices=SETS, default="practice")
    parser.add_argument("--player", action="append", metavar="NAME",
                        help="play only this player of the set; may be repeated")
    parser.add_argument("--bots", choices=BOTS, nargs="+", default=BOTS)
    parser.add_argument("--sessions", type=int, default=40, help="people met of each kind")
    parser.add_argument("--deals", type=int, choices=WINDOWS, default=WINDOWS[-1],
                        help="hands that each copy of the bot plays in a session")
    parser.add_argument("--seed", type=int, default=1, help="other seeds bring other people too")
    add_strategy_options(parser)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--save", type=Path, metavar="FILE", help="save the results as JSON")
    parser.add_argument("--report", type=Path, metavar="FILE",
                        help="print the results in a saved file and play nothing")
    parser.add_argument("--over", type=Path, metavar="FILE",
                        help="with --report: compare the adapting bot with the one in this file")
    args = parser.parse_args()
    if args.over and not args.report:
        parser.error("--over needs --report")
    if args.report:
        print(report(versions(args.report, args.over) if args.over else load(args.report)[0]))
        return
    if args.sessions < 2:
        parser.error("needs at least 2 sessions")
    kinds = SETS[args.set]
    for name in args.player or ():
        if name not in kinds:
            parser.error(f"--player must be one of {', '.join(kinds)}")
    kinds = {name: kinds[name] for name in args.player or kinds}
    if args.save:
        check_file(args.save)
    strategy = make_strategy(args)
    prior = load_prior(strategy, strategy_label(args, solve=False))
    warm_up()
    makers = {"baseline": lambda: GtoBot(strategy),
              "adapting": lambda: AdaptiveBot.fresh(strategy, prior)}
    results = play({bot: makers[bot] for bot in BOTS if bot in args.bots}, kinds, args.sessions,
                   args.deals, args.seed, args.workers)
    print(report(results))
    if args.save:
        save(args.save, results, set=args.set, seed=args.seed, deals=args.deals,
             sessions=args.sessions, strategy_sha256=strategy.checksums(), **strategy_details(args))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:  # it says what to do
        sys.exit(str(error))

"""Play the bot against Slumbot, a strong bot that anyone may play at slumbot.com.

    python -m pokerbot.slumbot results/slumbot.jsonl --hands 1000 --solve --adapt --trained FOLDER

Slumbot is Eric Jackson's work. It plays with 200 big blinds, which both players get back before
every hand, so FOLDER needs a strategy for that size (see `pokerbot/strategies/depths.py`). Without
one the bot plays its largest size, which is too careful with so many chips.

Finished hands are added to the file. Starting again with the same file goes on where it stopped,
and the adapting bot first learns from the hands in it. One hand is played at a time, with a pause
between requests, because the site is free and shared by everyone.

The site is told nothing but the bot's actions. If it does not answer, nobody knows whether an
action has arrived, so it is not sent again: the bot starts another hand. Every hand is noted in the
file when it begins, and one that was not finished with the chips that the bot had put in. Such
hands are long ones more often than not, so many of them would make the result unfair.

The same command with `--score` plays nothing and works out the result without most of the luck (see
`aivat`), from the hands in the file. That takes longer than playing them, so it can run next to the
match, again and again. With `--adapt` it also says what the bot would have won without adapting.
Scores are kept in a second file next to the first.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from pokerbot.adapting.adaptive import AdaptiveBot
from pokerbot.adapting.calibrate import load_prior
from pokerbot.game.boards import warm_up
from pokerbot.game.public import record_hand
from pokerbot.measuring import aivat
from pokerbot.measuring.match import summarize
from pokerbot.measuring.slumbot_site import BOT, NoAnswer, Table, replay
from pokerbot.shared.cli import (
    add_line, add_strategy_options, check_folder, commit, make_strategy, read_lines,
    strategy_details, strategy_label,
)
from pokerbot.shared.parallel import run_parallel
from pokerbot.strategies.bot import GtoBot

BLOCK = 120  # hands that are scored before the scores are saved


def read_file(path: Path, mend: bool = True) -> list[dict]:
    return [json.loads(line) for line in read_lines(path, mend)]


def finished_hands(lines: list[dict]) -> list[dict]:
    """The hands that were played to the end."""
    return [line for line in lines if "winnings" in line and "lost" not in line]


def report(lines: list[dict], scores: list[dict] = ()) -> str:
    """The chips won, and the results in `scores`."""
    hands = finished_hands(lines)
    text = [f"Chips won:                  {summarize([hand['winnings'] for hand in hands], 1)}"]
    never_dealt = sum("lost" in line and "hole" not in line for line in lines)
    unfinished = sum("begun" in line for line in lines) - len(hands) - never_dealt
    if unfinished:
        chips = sum(line.get("paid", 0) for line in lines if "lost" in line)
        text.append(f"{unfinished} more hands were not finished. The bot had put at least "
                    f"{chips:,} chips in them.")
    if len(scores) < 2:
        return "\n".join(text)
    chips = [hand["winnings"] for hand in hands[:len(scores)]]
    fair = [score["fair"] for score in scores]
    text += [f"In the first {len(scores):,} hands:",
             f"  chips won:                {summarize(chips, 1)}",
             f"  without most luck:        {summarize(fair, 1)}"]
    if "plain" in scores[0]:  # the bot adapted
        plain = [score["plain"] for score in scores]
        gain = [a - b for a, b in zip(fair, plain)]
        counts = np.array([score["counts"] for score in scores])
        error = 1.96 * counts.std(ddof=1) / math.sqrt(len(counts))
        text += [f"  if it had not adapted:    {summarize(plain, 1)}",
                 f"  what the adapting gained: {summarize(gain, 1)}",
                 "  The last two are right only if this is about 1: "
                 f"{counts.mean():.3f} ± {error:.3f}"]
    return "\n".join(text)


def learn(bot, hands: list[dict]) -> None:
    """Show the bot these hands, if it is one that learns."""
    if hasattr(bot, "hand_over"):
        for saved in hands:
            bot.hand_over(record_hand(replay(saved), BOT))


class Scorer:
    """Scores the hands of a match, each by a bot that has learned from all the hands before it, as
    in the match."""

    def __init__(self, bot, hands: list[dict]):
        self.bot, self.hands = bot, hands
        self.known = 0  # how many hands the bot has learned from

    def learn_until(self, count: int) -> None:
        assert count >= self.known
        learn(self.bot, self.hands[self.known:count])
        self.known = count

    def score(self, number: int) -> dict:
        self.learn_until(number)
        hand = replay(self.hands[number])
        score = aivat.score(hand, self.bot)
        line = {"number": number, "average": score.average, "parts": score.parts.tolist(),
                "reach": score.reach, "fair": score.fair()}
        if isinstance(self.bot, AdaptiveBot):
            plain = GtoBot(self.bot.strategy)
            line["plain"], line["counts"] = aivat.as_played_by(plain, hand, score)
            line["trust"] = self.bot.model.trust
        return line


def score_all(make_bot, hands: list[dict], path: Path, setup: dict, workers: int,
              stop: float) -> list[dict]:
    """Score the hands that have no score in the file at `path` yet, in order, and add them to it.

    The file begins with `setup`, and the code must also be the same for all its scores.
    """
    if any(not hand["theirs"] for hand in hands):
        raise SystemExit("Slumbot's cards are missing in some hands, so the luck cannot be removed")
    version = commit()
    if not version:
        raise SystemExit("The scores note the version of the code, which needs a copy made "
                         "with git")
    setup = setup | {"commit": version}
    first, *scores = read_file(path) or [setup]
    if first != setup:
        raise SystemExit(f"{path} holds scores from other code or settings")
    if not path.exists():
        add_line(path, setup)
    scorer = Scorer(make_bot(), hands)
    while len(scores) < len(hands) and time.monotonic() < stop:
        begin = len(scores)
        scorer.learn_until(begin)
        # Every process has its own copy of the bot, and gets its hands in order.
        block = run_parallel(lambda i: scorer.score(begin + i), min(BLOCK, len(hands) - begin),
                             workers)
        for line in block:
            add_line(path, line)
        scores += block
    return scores


class Match:
    """The hands in a file, and how to add more."""

    def __init__(self, path: Path, lines: list[dict]):
        self.path, self.lines = path, lines

    def note(self, line: dict) -> None:
        add_line(self.path, line)
        self.lines.append(line)

    def play_on(self, bot, count: int, stop: float) -> None:
        """Play until the file has `count` finished hands, or until the time `stop`."""
        hands = finished_hands(self.lines)
        learn(bot, hands)
        table, version, done = Table(bot), commit(), len(hands)
        while done < count and time.monotonic() < stop:
            begin = time.time()
            self.note({"begun": round(begin), "commit": version})
            try:
                saved = table.play()
            except BaseException as error:  # also when somebody stops the program
                self.note({"lost": repr(error), **(table.unfinished or {})})
                if not isinstance(error, NoAnswer):
                    raise
                print(f"Lost a hand: {error}", flush=True)
                continue
            self.note(saved | {"seconds": round(time.time() - begin, 1)})
            done += 1
            learn(bot, [saved])
            if done % 50 == 0:
                print(report(self.lines), flush=True)
        if done > 1:
            print(report(self.lines))


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pokerbot.slumbot", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", type=Path, help="where the hands are kept")
    parser.add_argument("--hands", type=int, default=100, help="how many the file should have")
    parser.add_argument("--minutes", type=float, default=math.inf,
                        help="stop after this time, once the hand or block of scores is done")
    parser.add_argument("--adapt", action="store_true", help="shift the betting to Slumbot's play")
    parser.add_argument("--score", action="store_true", help="play nothing, and score the hands")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="only for --score")
    add_strategy_options(parser)
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    stop = time.monotonic() + 60 * args.minutes
    check_folder(args.file.parent)
    strategy = make_strategy(args)
    if args.adapt:
        warm_up()
        prior = load_prior(strategy, strategy_label(args))

    def make_bot():
        return AdaptiveBot.fresh(strategy, prior) if args.adapt else GtoBot(strategy)

    lines = read_file(args.file, mend=not args.score)
    setup = {"setup": {**strategy_details(args), "adapt": args.adapt,
                       "strategy_sha256": strategy.checksums()}}
    if lines and lines[0] != setup:
        parser.error(f"{args.file} holds hands that were played with other settings")
    if args.score:
        path = args.file.with_suffix(".scores.jsonl")
        scores = score_all(make_bot, finished_hands(lines), path, setup, args.workers, stop)
        print(report(lines, scores))
        return
    match = Match(args.file, lines)
    if not lines:
        match.note(setup)
    match.play_on(make_bot(), args.hands, stop)

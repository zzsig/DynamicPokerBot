"""Play the bot against Slumbot, a strong bot that anyone may play at slumbot.com.

    python -m pokerbot.slumbot results/slumbot.jsonl --hands 1000 --solve --adapt --trained FOLDER

Slumbot is Eric Jackson's work. It plays with 200 big blinds, which both players get back before
every hand, so FOLDER needs a strategy for that size (see `pokerbot/depths.py`). Without one the bot
plays its largest size, which is too careful with so many chips.

Finished hands are added to the file. Starting again with the same file goes on where it stopped,
and the adapting bot first learns from the hands in it. One hand is played at a time, with a pause
between requests, because the site is free and shared by everyone.

The site is told nothing but the bot's actions. If it does not answer, nobody knows whether an action
has arrived, so it is not sent again: the bot starts another hand. Every hand is noted in the file when
it begins, and one that was not finished with the chips that the bot had put in. Such hands are long
ones more often than not, so many of them would make the result unfair.

The same command with `--score` plays nothing and works out the result without most of the luck (see
`aivat`), from the hands in the file. That takes longer than playing them, so it can run next to the
match, again and again. With `--adapt` it also says what the bot would have won without adapting.
Scores are kept in a second file next to the first.
"""

import argparse
import json
import math
import os
import re
import time
from http.client import HTTPException
from pathlib import Path
from random import SystemRandom
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from pokerbot import aivat
from pokerbot.adaptive import AdaptiveBot
from pokerbot.boards import warm_up
from pokerbot.calibrate import load_prior
from pokerbot.cards import DECK
from pokerbot.cli import (
    add_strategy_options, check_folder, commit, make_strategy, strategy_details, strategy_label)
from pokerbot.match import run_parallel, summarize
from pokerbot.opponents import GtoBot
from pokerbot.sessions import record_hand
from pokerbot.table import CALL, CHECK, FOLD, Action, Hand

SITE = "https://slumbot.com/api/"
STACK = 20_000
PAUSE = 0.5  # seconds between requests
WAITS = (5, 15, 60, 300, 900)  # seconds before trying again, when the site is busy or away
TIMEOUT = 60
BLOCK = 50  # hands that one process scores at a time
BOT, SLUMBOT = 0, 1  # the seats
LETTERS = {"k": CHECK, "c": CALL, "f": FOLD}


class NoAnswer(Exception):
    """The site did not answer, or could not."""


class Refused(Exception):
    """The site answered that the request was wrong."""


class Busy(Exception):
    """The site did nothing, because it had too many requests."""


def post(name: str, content: dict) -> dict:
    """Send one request to the site and return its answer."""
    request = Request(SITE + name, json.dumps(content).encode(),
                      {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=TIMEOUT) as response:
            answer = json.loads(response.read())
    except HTTPError as error:
        if error.code == 429:
            raise Busy(str(error)) from error
        if error.code >= 500:
            raise NoAnswer(str(error)) from error
        raise Refused(f"{error}: {error.read(500).decode(errors='replace')}") from error
    except (OSError, HTTPException, ValueError) as error:
        raise NoAnswer(str(error)) from error
    if "error_msg" in answer:
        raise Refused(answer["error_msg"])
    return answer


# The site writes a hand as text such as "b200c/kk/kb400c/": k is a check, c a call, f a fold, and b
# a bet or raise with everything that the player has bet on that street. A slash starts a street.

def read_actions(text: str) -> list[Action]:
    if not re.fullmatch(r"(b\d+|[kcf/])*", text):
        raise ValueError(f"Unknown actions: {text}")
    return [LETTERS.get(word) or Action("raise", int(word[1:]))
            for word in re.findall(r"b\d+|[kcf]", text)]


def write_action(action: Action) -> str:
    if action.kind == "raise":
        return f"b{action.raise_to}"
    return next(letter for letter, meaning in LETTERS.items() if meaning == action)


def read_hand(position: int, hole, board, actions: str, theirs=None) -> Hand:
    """The hand as the site describes it, with the bot in seat 0.

    `position` is 1 if the bot has the button. Cards that are not known are made up.
    """
    known = [*hole, *(theirs or ()), *board]
    spare = [card for card in DECK if card not in known]
    if theirs is None:
        theirs = [spare.pop(), spare.pop()]
    deck = [*hole, *theirs, *board]
    hand = Hand(deck + spare[:9 - len(deck)], BOT if position else SLUMBOT, STACK)
    for action in read_actions(actions):
        hand.act(action)
    return hand


class Table:
    """Plays hands on the site, one after another."""

    def __init__(self, bot, send=post, rng=None, sleep=time.sleep, clock=time.monotonic):
        self.bot, self._send, self._rng = bot, send, rng or SystemRandom()
        self._sleep, self._clock = sleep, clock
        self._token, self._next = None, clock()
        self.unfinished = None  # the hand that is being played, as far as it is known

    def _ask(self, name: str, **content) -> dict:
        """Send a request, not too soon after the last one, and again if the site was too busy."""
        for wait in (*WAITS, None):
            self._sleep(max(0.0, self._next - self._clock()))
            try:
                answer = self._send(name, content | ({"token": self._token} if self._token else {}))
            except Busy as error:
                if wait is None:
                    raise NoAnswer(str(error)) from error
                self._sleep(wait)
                continue
            finally:
                self._next = self._clock() + PAUSE
            self._token = answer.get("token", self._token)
            return answer

    def _begin(self) -> dict:
        """Ask for a new hand, which can safely be asked for twice."""
        for wait in WAITS:
            try:
                return self._ask("new_hand")
            except NoAnswer as error:
                print(f"No answer ({error}). Trying again in {wait} seconds.", flush=True)
                self._sleep(wait)
        return self._ask("new_hand")

    def play(self) -> dict:
        """Play one hand. The result can be saved, and `replay` reads it."""
        self.unfinished = {}
        answer = self._begin()
        position, hole = answer["client_pos"], answer["hole_cards"]
        actions, board = answer["action"], answer["board"]
        self.bot.new_hand()
        while answer.get("winnings") is None:
            hand = read_hand(position, hole, board, actions)
            if hand.finished or hand.actor != BOT or list(hand.board) != board:
                raise ValueError(f"The site's hand makes no sense: {answer}")
            self.unfinished = {"position": position, "hole": hole, "board": board,
                               "actions": actions, "paid": hand.contributed[BOT]}
            action = self.bot.act(hand.view(), self._rng)
            tried = self.unfinished["tried"] = write_action(action)
            answer = self._ask("act", incr=tried)
            # It must go on from the hand so far, with the bot's action next.
            before, now = read_actions(actions), read_actions(answer["action"])
            if now[:len(before) + 1] != [*before, action]:
                raise ValueError(f"The site did not play {tried} after {actions}: {answer}")
            actions, board = answer["action"], answer["board"]
        saved = {"position": position, "hole": hole, "board": board, "actions": actions,
                 "theirs": answer.get("bot_hole_cards") or None, "winnings": answer["winnings"],
                 "baseline": answer.get("baseline_winnings")}  # the site's own yardstick, not used here
        self.unfinished = saved
        replay(saved)  # makes sure that our own rules agree
        self.unfinished = None
        return saved


def replay(saved: dict) -> Hand:
    """The finished hand again, from what `Table.play` returned."""
    hand = read_hand(*(saved[name] for name in ("position", "hole", "board", "actions", "theirs")))
    if not hand.finished or list(hand.board) != saved["board"]:
        raise ValueError(f"The hand is not over, or its board is wrong: {saved}")
    if hand.folded is None and not saved["theirs"]:
        raise ValueError(f"Slumbot's cards are missing: {saved}")
    if hand.winnings()[BOT] != saved["winnings"]:
        raise ValueError(f"We get {hand.winnings()[BOT]}, not what the site says: {saved}")
    return hand


def read_file(path: Path, mend: bool = True) -> list[dict]:
    """The lines of a file, without a last one that is not complete.

    With `mend` that line is also removed from the file, so nobody else may be writing there.
    """
    if not path.exists():
        return []
    content = path.read_bytes()
    whole = content[:content.rfind(b"\n") + 1]
    if mend and whole != content:
        with path.open("r+b") as file:
            file.truncate(len(whole))
    return [json.loads(line) for line in whole.splitlines()]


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
        text.append(f"{unfinished} more hands were not finished. The bot had put at least {chips:,} "
                    "chips in them.")
    if len(scores) < 2:
        return "\n".join(text)
    chips = [hand["winnings"] for hand in hands[:len(scores)]]
    fair = [score["fair"] for score in scores]
    text += [f"In the first {len(scores):,} hands:",
             f"  chips won:                {summarize(chips, 1)}",
             f"  without most luck:        {summarize(fair, 1)}"]
    if "plain" in scores[0]:
        plain = [score["plain"] for score in scores]
        gain = [a - b for a, b in zip(fair, plain)]
        counts = np.array([score["counts"] for score in scores])
        error = 1.96 * counts.std(ddof=1) / math.sqrt(len(counts))
        text += [f"  if it had not adapted:    {summarize(plain, 1)}",
                 f"  what the adapting gained: {summarize(gain, 1)}",
                 f"  The last two are right only if this is about 1: {counts.mean():.3f} ± {error:.3f}"]
    return "\n".join(text)


def score_block(bot, hands: list[dict], first: int, last: int) -> list[dict]:
    """Score the hands from number `first` up to `last`, with a new `bot` that learns from all of them."""
    adapting = isinstance(bot, AdaptiveBot)
    scores = []
    for number, saved in enumerate(hands[:last]):
        hand = replay(saved)
        if number >= first:
            score = aivat.score(hand, bot)
            line = {"number": number, "average": score.average, "parts": score.parts.tolist(),
                    "reach": score.reach, "fair": score.fair()}
            if adapting:
                line["plain"], line["counts"] = aivat.as_played_by(GtoBot(bot.strategy), hand, score)
                line["trust"] = bot.model.trust
            scores.append(line)
        if adapting:
            bot.hand_over(record_hand(hand, BOT))
    return scores


def score_all(make_bot, hands: list[dict], path: Path, setup: dict, workers: int,
              stop: float) -> list[dict]:
    """Score the hands that have no score in the file at `path` yet, in order, and add them to it.

    The file begins with `setup`, and the code must also be the same for all its scores.
    """
    if any(not hand["theirs"] for hand in hands):
        raise SystemExit("Slumbot's cards are missing in some hands, so the luck cannot be removed")
    version = commit()
    if not version:
        raise SystemExit("The scores note the version of the code, which needs a copy made with git")
    setup = setup | {"commit": version}
    first, *scores = read_file(path) or [setup]
    if first != setup:
        raise SystemExit(f"{path} holds scores from other code or settings")
    if not path.exists():
        path.write_text(json.dumps(setup) + "\n")
    while len(scores) < len(hands) and time.monotonic() < stop:
        starts = range(len(scores), len(hands), BLOCK)[:workers]
        blocks = run_parallel(lambda i: score_block(make_bot(), hands, starts[i],
                                                    min(starts[i] + BLOCK, len(hands))),
                              len(starts), workers)
        with path.open("a") as file:
            for line in (line for block in blocks for line in block):
                file.write(json.dumps(line) + "\n")
                scores.append(line)
    return scores


def main():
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
    args = parser.parse_args()
    stop = time.monotonic() + 60 * args.minutes
    check_folder(args.file.parent)
    strategy = make_strategy(args)
    if args.adapt:
        warm_up()
        prior = load_prior(strategy, strategy_label(args, solve=False))

    def make_bot():
        return AdaptiveBot.fresh(strategy, prior) if args.adapt else GtoBot(strategy)

    lines = read_file(args.file, mend=not args.score)
    setup = {"setup": {**strategy_details(args), "adapt": args.adapt,
                       "strategy_sha256": strategy.checksums()}}
    if lines and lines[0] != setup:
        parser.error(f"{args.file} holds hands that were played with other settings")
    if args.score:
        path = args.file.with_suffix(".scores.jsonl")
        print(report(lines, score_all(make_bot, finished_hands(lines), path, setup, args.workers,
                                      stop)))
        return
    if not lines:
        lines = [setup]
        args.file.write_text(json.dumps(setup) + "\n")
    bot = make_bot()
    if args.adapt:
        for hand in finished_hands(lines):
            bot.hand_over(record_hand(replay(hand), BOT))
    table, version = Table(bot), commit()
    count = len(finished_hands(lines))
    with args.file.open("a") as file:
        def note(line):
            file.write(json.dumps(line) + "\n")
            file.flush()
            lines.append(line)

        while count < args.hands and time.monotonic() < stop:
            begin = time.time()
            note({"begun": round(begin), "commit": version})
            try:
                saved = table.play()
            except BaseException as error:  # also when somebody stops the program
                note({"lost": repr(error), **(table.unfinished or {})})
                if not isinstance(error, NoAnswer):
                    raise
                print(f"Lost a hand: {error}", flush=True)
                continue
            note(saved | {"seconds": round(time.time() - begin, 1)})
            count += 1
            if args.adapt:
                bot.hand_over(record_hand(replay(saved), BOT))
            if count % 50 == 0:
                print(report(lines), flush=True)
    if count > 1:
        print(report(lines))


if __name__ == "__main__":
    main()

"""Plays hands on slumbot.com. See `slumbot.py` for what we keep to there."""

import json
import re
import time
from http.client import HTTPException
from random import SystemRandom
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from pokerbot.game.cards import DECK
from pokerbot.game.table import CALL, CHECK, FOLD, Action, Hand

SITE = "https://slumbot.com/api/"
STACK = 20_000
PAUSE = 0.5  # seconds between requests
WAITS = (5, 15, 60, 300, 900)  # seconds before trying again, when the site is busy or away
TIMEOUT = 60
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
                 "theirs": answer.get("bot_hole_cards") or None, "winnings": answer["winnings"]}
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

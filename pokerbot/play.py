"""Play against the adapting bot in your browser: `python -m pokerbot.play`.

It plays our own trained strategy, works out the turn and river while you play (see
`pokerbot/search.py`), and shifts its betting to how you play. It downloads the strategy the first
time. A switch on the page lets it work out the flop too, and all three streets against your habits
(see `pokerbot/exploit.py`). It is off at every start.

A game goes on, hand after hand, until one player has all the chips. The next game then starts with
the same stacks, or with others that you choose.

The page runs on this computer only. Finished hands are kept in `data/play/hands.jsonl`, so the
bot still knows you, and your result is still there, the next time you start it.
"""

import argparse
import json
import tarfile
import webbrowser
from collections import defaultdict, deque
from dataclasses import dataclass, replace
from datetime import datetime
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from random import Random, SystemRandom
from threading import Lock

import eval7
import numpy as np

from pokerbot import baseline, download
from pokerbot.adaptive import AdaptiveBot
from pokerbot.boards import warm_up
from pokerbot.calibrate import load_prior
from pokerbot.cards import hand_value
from pokerbot.cli import add_strategy_options, make_strategy, strategy_label
from pokerbot.exploit import ExploitStrategy
from pokerbot.luck import board_luck
from pokerbot.match import summarize
from pokerbot.opponent_model import group
from pokerbot.public import FOLD_, KIND, RAISE_, PublicState, walk
from pokerbot.search import SearchStrategy
from pokerbot.sessions import record_hand
from pokerbot.strategy import Decision
from pokerbot.table import BIG_BLIND, FOLD, STACK, STREETS, Action, Hand, PlayerActed, View

YOU, BOT = 0, 1
PAGE = Path(__file__).with_name("play.html")
RECENT_HANDS = 20
RECENT_DECISIONS = 50
NO_ARTICLE = ("two pair", "trips", "quads")
MAX_REQUEST = 10_000  # bytes
# A winner is only named after this many hands, with a rate this many margins away from zero.
CLEAR_HANDS = 100
CLEAR_MARGINS = 1.5
# With this many chips in the game, no hand is played for more than the strategy was made for.
MOST_CHIPS = 2 * STACK


class Refused(Exception):
    """A request that does not fit the state of the game."""


@dataclass(frozen=True, slots=True)
class Choice:
    """One decision of the bot, with what the baseline would have played.

    There is no `base` where the bot solved against your habits. Working that out as well would
    make you wait about twice as long.
    """

    view: View
    base: Decision | None
    adapted: Decision
    action: Action

    @property
    def moved(self) -> float:
        """The share of its play that the bot moved away from the baseline."""
        return sum(abs(new - old) for new, old in
                   zip(self.adapted.probabilities, self.base.probabilities)) / 2


class Game:
    """One person against one bot, in one game after another.

    Nothing here is safe to share by threads.
    """

    def __init__(self, strategy, prior, file: Path, rng: Random | None = None):
        self.strategy, self.prior, self.file = strategy, prior, file
        self.rng = rng or SystemRandom()
        self.flop_play = False  # whether to solve against your habits from the flop on
        self._clear()
        for number, (hand, chips) in enumerate(read_hands(file)):
            if number % 500 == 0:
                print(f"Learning from your saved hands, from number {number + 1:,}...", flush=True)
            if hand is None:  # you had asked for a new game
                self._begin(chips)
                continue
            if chips is not None:
                self.chips = chips
            self.hand = hand
            self._count()
            if chips is None:
                self.first_hand = len(self.results)
            else:
                self._count_game()
                self._carry_over()
        self._deal()

    def _clear(self):
        self.start = self.chips = (STACK, STACK)  # yours and the bot's, before the current hand
        self.first_hand = 0  # how many hands were finished before this game began
        self.games = [0, 0]  # won by you and by the bot
        self.bot = AdaptiveBot.fresh(self.strategy, self.prior)
        self.results: list[int] = []  # your chips won in each hand
        self.adjusted: list[int] = []  # the same without the luck of the board cards
        self.recent: list[dict] = []
        self.moves = deque(maxlen=RECENT_DECISIONS)  # from finished hands since the start
        # For each (street, group of situations): decisions, your actions, the usual actions.
        self.habits = defaultdict(lambda: [0, np.zeros(3), np.zeros(3)])

    def _deal(self):
        self.hand = Hand.deal(self.rng, len(self.results) % 2, min(self.chips))
        self.choices: list[Choice] = []
        self.revealed = False
        self._choose_solver()
        self._let_bot_act()

    def _choose_solver(self):
        """Decide how the bot plays this hand from the flop on. That must not change once it is there,
        because it takes its own earlier play in the hand into account."""
        self.solver = self._make_solver() if self.flop_play else None

    def _make_solver(self) -> ExploitStrategy:
        """It knows your habits up to now, so every hand needs a new one."""
        return ExploitStrategy(self.strategy.base, self.bot.model,
                               replace(self.strategy.settings, first_street="flop"), self.bot.settings)

    # What the person can do. `hand` and `step` say what they were looking at, so that a double
    # click or a second browser tab cannot act on something they have not seen.

    def act(self, hand: int, step: int, kind: str, raise_to: int = 0) -> None:
        self._check_current(hand, step)
        if self.hand.finished:
            raise Refused("The hand is over")
        action = Action(kind, raise_to) if kind == "raise" else Action(kind)
        if action == FOLD and not self.hand.view().to_call:
            raise Refused("You can check for free")
        try:
            self.hand.act(action)
        except ValueError as error:
            raise Refused(str(error)) from error
        self._let_bot_act()

    def next_hand(self, hand: int) -> None:
        self._check_current(hand)
        if not self.hand.finished:
            raise Refused("Finish this hand first")
        self._carry_over()
        self._deal()

    def new_game(self, hand: int, you: int, bot: int) -> None:
        """Leave this game, which then counts for nobody, and start one with these stacks."""
        self._check_current(hand)
        if not self.hand.finished and any(
                isinstance(event, PlayerActed) and event.seat == YOU for event in self.hand.history):
            raise Refused("Finish this hand first")
        if min(you, bot) < BIG_BLIND or you + bot > MOST_CHIPS:
            raise Refused(f"Each stack must be at least 1 big blind, and both together at most "
                          f"{MOST_CHIPS // BIG_BLIND}")
        self._begin((you, bot))
        save_line(self.file, {"new_game": self.start})
        self._deal()

    def _begin(self, chips: tuple[int, int]) -> None:
        self.start = self.chips = chips
        self.first_hand = len(self.results)

    def _carry_over(self) -> None:
        """Set the stacks for the next hand, or for a new game if this one is over."""
        self.chips = self._chips_after()
        if not all(self.chips):
            self._begin(self.start)

    def _count_game(self) -> None:
        after = self._chips_after()
        if not all(after):
            self.games[YOU if after[YOU] else BOT] += 1

    def _chips_after(self) -> tuple[int, int]:
        """What each player has now that the hand is over."""
        won = self.hand.winnings()
        return self.chips[YOU] + won[YOU], self.chips[BOT] + won[BOT]

    def reveal(self, hand: int) -> None:
        self._check_current(hand)
        if not self.hand.finished:
            raise Refused("The bot's cards stay hidden until the hand is over")
        self.revealed = True

    def set_flop_play(self, on: bool) -> None:
        """Solve against your habits from the flop on, or stop that. A hand that has its flop goes on
        as it began."""
        if on:
            if not isinstance(self.strategy, SearchStrategy):
                raise Refused("The bot was started with --no-solve, so it cannot work out the flop")
            try:
                self._make_solver()
            except RuntimeError as error:  # a C part is missing
                raise Refused(str(error).rstrip(".")) from error
        self.flop_play = on
        if not self.hand.board:
            self._choose_solver()

    def start_over(self) -> None:
        """Forget everything about this player. The old hands stay in a file of their own."""
        if self.file.exists():
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            self.file.rename(self.file.with_name(f"hands-until-{stamp}.jsonl"))
        self._clear()
        self._deal()

    @property
    def number(self) -> int:
        """The current hand, counted from 1."""
        return len(self.results) + (not self.hand.finished)

    def _check_current(self, hand, step=None):
        if hand != self.number or step not in (None, len(self.hand.history)):
            raise Refused("The table has moved on")

    def _let_bot_act(self):
        while not self.hand.finished and self.hand.actor == BOT:
            view = self.hand.view()
            if self.solver and view.street in self.solver.solved_streets:
                base, adapted = None, self.solver.decide(view)
            else:
                base = self.strategy.decide(view)
                adapted = self.bot.adjust(view, base)
            action = adapted.pick(self.rng)
            self.choices.append(Choice(view, base, adapted, action))
            self.hand.act(action)
        if self.hand.finished:
            save_hand(self.file, self.hand, self.chips)
            self._count()
            self._count_game()
            self.moves.extend(choice.moved for choice in self.choices if choice.base)

    def _count(self):
        """Add the finished hand to the results, and let the bot learn from it."""
        hand = self.hand
        self.bot.hand_over(record_hand(hand, BOT))
        self.results.append(hand.winnings()[YOU])
        self.adjusted.append(round(self.results[-1] - board_luck(hand)))
        shown = hand.folded is None
        self.recent = [*self.recent, {
            "number": len(self.results), "cards": hand.holes[YOU], "board": hand.board,
            "bot_cards": hand.holes[BOT] if shown else None, "won": self.results[-1],
        }][-RECENT_HANDS:]
        if hand.stack < self.bot.settings.smallest_stack:
            return
        for state, event in walk(hand.history, hand.button, hand.stack):
            if isinstance(event, PlayerActed) and event.seat == YOU:
                situation = state.situation(YOU)
                habit = self.habits[state.street, group(situation)]
                habit[0] += 1
                habit[1][KIND[event.action.kind]] += 1
                habit[2] += self.prior.rates(situation)

    def state(self) -> dict:
        """Everything the page shows. The bot's cards are only in it when you may see them."""
        hand = self.hand
        shown = hand.finished and (hand.folded is None or self.revealed)
        after = self._chips_after() if hand.finished else self.chips
        turn = None
        if not hand.finished:
            view = hand.view()
            turn = {"to_call": view.to_call, "min": view.min_raise_to, "max": view.max_raise_to}
        return {
            "hand": self.number, "step": len(hand.history), "button": hand.button,
            "cards": hand.holes[YOU], "bot_cards": hand.holes[BOT] if shown else None,
            "frames": frames(hand, self.chips), "turn": turn,
            "chips": self.chips, "chips_after": after, "over": not all(after),
            "start": self.start, "most_chips": MOST_CHIPS,
            "game": sum(self.games) + all(after), "games": self.games,
            "game_hand": self.number - self.first_hand,
            "won": hand.winnings()[YOU] if hand.finished else None,
            "folded": hand.folded,
            "made": [made_hand(hole + hand.board) for hole in hand.holes]
                    if hand.finished and hand.folded is None else None,
            "choices": [describe_choice(choice, self.chips) for choice in self.choices] if shown else [],
            "results": self.results, "rate": rate(self.results),
            "adjusted": self.adjusted, "adjusted_rate": rate(self.adjusted),
            "verdict": verdict(self.adjusted),
            "recent": self.recent[::-1],
            "flop_play": {"on": self.flop_play, "now": self.solver is not None,
                          "possible": isinstance(self.strategy, SearchStrategy),
                          "smallest_stack": self.bot.settings.smallest_solved},
            "read": self._read(), "habits": self._habit_rows(),
        }

    def _read(self) -> dict:
        model = self.bot.model
        likeliest, chance = next(iter(model.models["types"].likely().items()))
        return {"trust": model.trust, "model": model.best, "hands": model.hands,
                "type": likeliest, "type_chance": chance,
                "resets": model.resets, "smallest_stack": self.bot.settings.smallest_stack,
                "decisions": len(self.moves),
                "moved": sum(self.moves) / len(self.moves) if self.moves else 0.0}

    def _habit_rows(self) -> list[dict]:
        rows = []
        for street in STREETS:
            for name in ("facing a bet", "free"):
                if (street, name) in self.habits:
                    count, yours, usual = self.habits[street, name]
                    rows.append({
                        "street": street, "facing": name == "facing a bet", "count": count,
                        "fold": yours[FOLD_] / count, "usual_fold": usual[FOLD_] / count,
                        "raise": yours[RAISE_] / count, "usual_raise": usual[RAISE_] / count})
        return rows


def frames(hand: Hand, chips: tuple[int, int]) -> list[dict]:
    """The table after each step of the hand, so that the page can play the steps one by one.

    `chips` is what each player had before it, which may be more than they can lose in it.
    """
    state = PublicState(hand.button, hand.stack)

    def frame(**step):
        return {"street": state.street, "board": state.board, "bets": tuple(state.bets),
                "stacks": tuple(had - paid for had, paid in zip(chips, state.paid)), "pot": sum(state.paid),
                "seat": None, "text": None, **step}

    result = [frame()]
    for event in hand.history:
        text, seat = None, None
        if isinstance(event, PlayerActed):
            seat, text = event.seat, describe_action(state, event.seat, event.action, chips)
        state.apply(event)
        result.append(frame(seat=seat, text=text))
    return result


def describe_action(state: PublicState, seat: int, action: Action, chips: tuple[int, int]) -> str:
    """An action as said at a table, such as "Bet 300". `state` is from just before it, and
    `chips` is what each player had before the hand."""
    if action.kind == "raise":
        text = f"Raise to {action.raise_to:,}" if max(state.bets) else f"Bet {action.raise_to:,}"
        all_in = action.raise_to - state.bets[seat] == state.stack - state.paid[seat]
    else:
        owed = state.to_call(seat)
        text = f"Call {owed:,}" if action.kind == "call" else action.kind.capitalize()
        all_in = action.kind == "call" and owed == state.stack - state.paid[seat]
    if not all_in:
        return text
    if chips[seat] == state.stack:
        return text + ", all in"
    if action.kind == "call":  # the other player is all in, and this one has chips left
        return text
    return text + (", puts you all in" if seat == BOT else ", puts the bot all in")


def made_hand(cards) -> str:
    """The best hand in the cards, such as "a pair" or "two pair"."""
    name = eval7.handtype(hand_value(cards)).lower()
    return name if name in NO_ARTICLE else f"a {name}"


def describe_choice(choice: Choice, chips: tuple[int, int]) -> dict:
    view = choice.view
    state = PublicState(view.button, view.stack)
    for event in view.history:
        state.apply(event)
    usually = choice.base.probabilities if choice.base else [None] * len(choice.adapted.actions)
    return {"street": view.street, "options": [
        {"text": describe_action(state, view.seat, action, chips), "usual": usual, "played": played,
         "chosen": action == choice.action}
        for action, usual, played in zip(choice.adapted.actions, usually,
                                         choice.adapted.probabilities)]}


def rate(results: list[int]) -> dict | None:
    """Your big blinds per 100 hands with its 95% range, once there are enough hands for one."""
    if len(results) < 30:
        return None
    result = summarize(results, 1)
    return {"rate": result.rate, "margin": result.margin}


def verdict(results: list[int]) -> str | None:
    """Who is ahead: "winning" or "losing" if that is clear, "ahead" or "behind" if it may still
    flip, "close" if it is open, and None before there is a rate.

    The page is read after every hand, and a 95% range is only meant for one look. Between equal
    players it left out zero at some point in 27 to 43% of simulated 500-hand matches. With the
    limits here that fell to 1 to 5% for most styles, but it was about 1 in 10 in one sample of a
    player with rare, very large results.
    """
    found = rate(results)
    if found is None:
        return None
    size = abs(found["rate"])
    if size <= found["margin"]:
        return "close"
    clear = len(results) >= CLEAR_HANDS and size > CLEAR_MARGINS * found["margin"]
    if found["rate"] > 0:
        return "winning" if clear else "ahead"
    return "losing" if clear else "behind"


def save_line(file: Path, content: dict) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a") as stream:
        stream.write(json.dumps(content) + "\n")


def save_hand(file: Path, hand: Hand, chips: tuple[int, int]) -> None:
    actions = [[event.action.kind, event.action.raise_to] for event in hand.history
               if isinstance(event, PlayerActed)]
    deck = [*hand.holes[0], *hand.holes[1], *hand.runout]
    save_line(file, {"button": hand.button, "deck": deck, "actions": actions, "chips": chips})


def read_hands(file: Path) -> list[tuple[Hand | None, tuple[int, int] | None]]:
    """The saved hands, each with the chips that both players had before it.

    The chips are None in hands from before there were games. Where you asked for a new game, there
    are chips but no hand. A last line cut off by a crash is removed from the file.
    """
    if not file.exists():
        return []
    content = file.read_bytes()
    whole = content[:content.rfind(b"\n") + 1]
    if whole != content:
        with file.open("r+b") as stream:
            stream.truncate(len(whole))
    hands = []
    for number, line in enumerate(whole.splitlines(), 1):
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


def make_server(game: Game, port: int) -> ThreadingHTTPServer:
    """A server for this computer only. Port 0 picks a free one."""
    lock = Lock()
    actions = {"/api/act": game.act, "/api/next": game.next_hand, "/api/reveal": game.reveal,
               "/api/new-game": game.new_game, "/api/flop-play": game.set_flop_play,
               "/api/start-over": game.start_over}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if not self._is_local():
                return
            if self.path == "/":
                self._send(200, "text/html; charset=utf-8", PAGE.read_bytes())
            elif self.path == "/api/state":
                with lock:
                    self._send_json(200, game.state())
            else:
                self._send_json(404, {"error": "There is nothing here"})

        def do_POST(self):
            if not self._is_local():
                return
            # Other websites cannot send this type without asking, and this server never agrees.
            if self.headers.get_content_type() != "application/json":
                return self._send_json(415, {"error": "Send JSON"})
            if self.path not in actions:
                return self._send_json(404, {"error": "There is nothing here"})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 <= size <= MAX_REQUEST:
                    raise ValueError
                arguments = json.loads(self.rfile.read(size))
                check_arguments(self.path, arguments)
            except ValueError:
                return self._send_json(400, {"error": "That request makes no sense"})
            with lock:
                try:
                    actions[self.path](**arguments)
                    status, extra = 200, {}
                except Refused as error:
                    status, extra = 409, {"error": str(error)}
                self._send_json(status, game.state() | extra)

        def _is_local(self) -> bool:
            """Refuse other names for this computer, which a hostile website could make up."""
            name = self.headers.get("Host", "").rsplit(":", 1)[0]
            if name in ("127.0.0.1", "localhost"):
                return True
            self._send_json(403, {"error": "Open this page as localhost"})
            return False

        def _send_json(self, status, content):
            self._send(status, "application/json", json.dumps(content).encode())

        def _send(self, status, kind, body):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def check_arguments(path: str, arguments) -> None:
    """Raise ValueError unless a request has the arguments its action needs, of the right types."""
    needed = {"/api/act": {"hand": int, "step": int, "kind": str, "raise_to": int},
              "/api/new-game": {"hand": int, "you": int, "bot": int},
              "/api/flop-play": {"on": bool},
              "/api/next": {"hand": int}, "/api/reveal": {"hand": int}, "/api/start-over": {}}[path]
    if type(arguments) is not dict or {k: type(v) for k, v in arguments.items()} != needed:
        raise ValueError(f"{path} needs {needed}")


def main():
    parser = argparse.ArgumentParser(description="Play against the adapting bot in your browser.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    parser.add_argument("--no-solve", dest="solve", action="store_const", const=None, default="turn",
                        help="look up the turn and river too, for a computer that is too slow or "
                             "has no C compiler")
    add_strategy_options(parser, solve=False)
    args = parser.parse_args()
    if not args.trained and not args.gaps:
        try:
            download.get()
        except (OSError, ValueError, HTTPException, tarfile.TarError) as error:
            parser.exit(1, f"The bot's strategy is not ready yet. {baseline.describe_error(error)}\n")
    print("Loading the bot...", flush=True)
    try:
        strategy = make_strategy(args)
        prior = load_prior(strategy, strategy_label(args, solve=False))
        warm_up()
        game = Game(strategy, prior, baseline.data_dir() / "play" / "hands.jsonl")
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    except RuntimeError as error:  # it cannot solve here
        parser.exit(1, f"{error} Or play without solving: add --no-solve.\n")
    try:
        server = make_server(game, args.port)
    except OSError as error:
        parser.exit(1, f"Cannot use port {args.port} ({error.strerror}). If the bot is already "
                       "running, use that one: two at once would mix up your saved hands. "
                       "Otherwise try --port 8001\n")
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"Play at {address} (press Ctrl+C here to stop)", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

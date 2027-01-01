"""Play against the adapting bot in your browser: `python -m pokerbot.play`.

It plays our own trained strategy, works out the turn and river while you play (see
`pokerbot/solving/search.py`), and shifts its betting to how you play. It downloads the strategy
the first time. A switch on the page lets it work out the flop too, and all three streets against
your habits (see `pokerbot/adapting/exploit.py`). It is off at every start.

A game goes on, hand after hand, until one player has all the chips. The next game then starts with
the same stacks, or with others that you choose.

The page runs on this computer only. Finished hands are kept in `data/play/hands.jsonl`, so the
bot still knows you, and your result is still there, the next time you start it.
"""

import argparse
import tarfile
import webbrowser
from http.client import HTTPException

from pokerbot.adapting.calibrate import load_prior
from pokerbot.game.boards import warm_up
from pokerbot.page.game import Game
from pokerbot.page.server import Server
from pokerbot.shared.cli import add_strategy_options, make_strategy, strategy_label
from pokerbot.strategies import baseline, download


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Play against the adapting bot in your browser.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    parser.add_argument("--no-solve", dest="solve", action="store_const", const=None,
                        default="turn",
                        help="look up the turn and river too, for a computer that is too slow or "
                             "has no C compiler")
    add_strategy_options(parser, solve=False)
    return parser


def open_game(args) -> Game:
    """The bot of these options, with everything that you played before."""
    strategy = make_strategy(args)
    prior = load_prior(strategy, strategy_label(args))
    warm_up()
    return Game(strategy, prior, baseline.data_dir() / "play" / "hands.jsonl")


def main():
    parser = make_parser()
    args = parser.parse_args()
    if not args.trained and not args.gaps:
        try:
            download.get()
        except (OSError, ValueError, HTTPException, tarfile.TarError) as error:
            reason = baseline.describe_error(error)
            parser.exit(1, f"The bot's strategy is not ready yet. {reason}\n")
    print("Loading the bot...", flush=True)
    try:
        game = open_game(args)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    except RuntimeError as error:  # it cannot solve here
        parser.exit(1, f"{error} Or play without solving: add --no-solve.\n")
    try:
        server = Server(game, args.port)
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

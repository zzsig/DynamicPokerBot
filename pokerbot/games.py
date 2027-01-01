"""Starts `python -m pokerbot.games`. The code is in `measuring/games.py`."""

import sys

from pokerbot.measuring.games import main

if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:  # it says what to run first
        sys.exit(str(error))

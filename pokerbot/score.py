"""Starts `python -m pokerbot.score`. The code is in `measuring/score.py`."""

import sys

from pokerbot.measuring.score import main

if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:  # it says what to do
        sys.exit(str(error))

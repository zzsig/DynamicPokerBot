"""Starts `python -m pokerbot match`, `attack` or `watch`. The code is in
`measuring/commands.py`."""

import sys

from pokerbot.measuring.commands import main

if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:  # it says what to run first
        sys.exit(str(error))

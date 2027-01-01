"""Starts `python -m pokerbot.sessions`. The code is in `measuring/sessions.py`."""

import sys

from pokerbot.measuring.sessions import main

if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:  # it says what to run first
        sys.exit(str(error))

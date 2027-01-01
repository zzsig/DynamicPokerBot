"""Starts `python -m pokerbot.calibrate`. The code is in `adapting/calibrate.py`."""

import sys

from pokerbot.adapting.calibrate import main

if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:  # it says what to run first
        sys.exit(str(error))

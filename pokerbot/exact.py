"""Starts `python -m pokerbot.exact`. The code is in `training/exact.py`."""

import sys

from pokerbot.training.exact import main

if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as error:  # it says what is wrong
        sys.exit(str(error))

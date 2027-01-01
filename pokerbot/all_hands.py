"""Starts `python -m pokerbot.all_hands`. The code is in `training/all_hands.py`."""

import sys

from pokerbot.training.all_hands import main

if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, MemoryError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit("Stopped. The last saved stage is complete.")

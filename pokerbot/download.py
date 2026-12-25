"""Fetch the strategy that the bot plays: `python -m pokerbot.download`.

We trained it ourselves, once for each of eleven stack sizes from 3 to 100 big blinds (see
MEASUREMENTS.md). It is one packed file in this project's releases on GitHub, with everything that
`pokerbot.depths` needs and the habits that `pokerbot.calibrate` measured. Unpacked it takes 1 GB.

To play another strategy by default, pack its folder the same way, put it in a new release, and
change `NAME`, `BYTES` and `SHA256`. The old folder stays in the data folder until you delete it.
"""

import argparse
import shutil
import tarfile
from http.client import HTTPException
from pathlib import Path

from pokerbot.baseline import data_dir, describe_error, fetch

NAME = "stack-sizes-v2"  # of the folder, and what the release is called after `strategy-`
BYTES = 363_567_204
SHA256 = "e95c21a4147a9851573b0a53917cf2793730b2799cad0fd222e09bd33050cf54"
UNPACKED_GB = 0.99


def folder() -> Path:
    return data_dir() / NAME


def is_ready() -> bool:
    return folder().is_dir()


def check() -> None:
    if not is_ready():
        raise FileNotFoundError("Run `python -m pokerbot.download` first")


def get() -> None:
    """Download and unpack the strategy, unless it is there already."""
    if is_ready():
        return
    target = folder()
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.with_name(f"{NAME}.tar.xz")
    needed = UNPACKED_GB + BYTES / 1e9
    if shutil.disk_usage(target.parent).free < needed * 1e9:
        raise OSError(f"The strategy needs {needed:.1f} GB of free disk space in {target.parent}.")
    print(f"Downloading the bot's strategy ({BYTES / 1e6:.0f} MB, only once)...", flush=True)
    fetch(f"https://github.com/zzsig/DynamicPokerBot/releases/download/strategy-{NAME}/"
          f"{archive.name}", archive, SHA256)
    print("Unpacking it (about a minute)...", flush=True)
    temporary = target.with_name(f"{NAME}.partial")
    shutil.rmtree(temporary, ignore_errors=True)
    with tarfile.open(archive, "r:xz") as packed:
        packed.extractall(temporary, filter="data")
    # The folder only gets its real name once it is complete.
    (temporary / NAME).rename(target)
    temporary.rmdir()
    archive.unlink()


def main():
    argparse.ArgumentParser(description="Download the strategy that the bot plays.",
                            epilog="Set POKERBOT_DATA to keep it in another folder.").parse_args()
    try:
        get()
    except (OSError, ValueError, HTTPException, tarfile.TarError) as error:
        raise SystemExit(f"The strategy is not ready yet. {describe_error(error)}") from None
    print(f"The strategy is ready in {folder()}")


if __name__ == "__main__":
    main()

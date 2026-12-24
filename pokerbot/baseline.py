"""Fetch the published strategy and turn it into files the bot can read quickly.

The bot plays our own strategy unless told otherwise (see `pokerbot.download`). This one is only
needed for `--published`, and to play against it.

The strategy is release v0.5.3 of CFR-NLHE-6max (MIT licensed code by Davide Berweger
Gaillard). Nothing from it is copied into this repository. `python -m pokerbot.baseline`
downloads it into the data folder, checks every file against the hashes below and converts it.

The project's poker engine, `pokers`, has no confirmed licence. It is not downloaded or used
here: only modules that do not import it are loaded, and `pokerbot.table` runs the hands.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import ssl
import sys
import tarfile
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from multiprocessing import Pool
from pathlib import Path
from random import Random
from threading import Event, Lock, Semaphore

import numpy as np
import orjson

from pokerbot.cards import DECK, compare, preflop_class
from pokerbot.table import BOARD_SIZE

REPOSITORY = "dberweger2017/deepcfr-texas-no-limit-holdem-6-players"
RELEASE = "v0.5.3"
COMMIT = "74f1be71c1b0f4851dac5e701862e22a1290da23"
# Of the project's files, names included. GitHub may pack the same files differently another day,
# so the archive itself is not a safe thing to check.
SOURCE_SHA256 = "93da78697e7ca05568a3ecdfa17d897f8d67ebeb1e7f8697941042f509369792"
SCHEMA = "hu100-native-reopening-ordered-history-equity-k50-menu-v2"
ENTRIES = 97_290_578
_MODEL = "O5B-HU100-K50-menu-v2-frozen-average-seed-2026100601.jsonl.gz"
MODEL_PARTS = tuple(f"{_MODEL}.part-{n:03d}" for n in (1, 2, 3))
SHA256 = {
    MODEL_PARTS[0]: "3a0a95117efe3fafc1c99a93563683de57f976ec776ee0b755daf682af5a66c7",
    MODEL_PARTS[1]: "9ef0c480cc7ffea65a22c01d986b4ad6522060445d855a5e73734fcec3160592",
    MODEL_PARTS[2]: "f4171fa4309ada3df445cf0f70ff333296f4be4ff285eec88c1f51e49089f0e6",
    "flop-k50.bin": "084e243ded9fe93ad03cd59601f22f16c3210592f51e1e3646a60983b572c111",
    "turn-k50.bin": "c0bc6a8aa0535553118109d18a32d3b4dc6880e937c263cdc87472b1ae9f168f",
    "river-k50.bin": "70c1cb5ecf4cd292e4c89dc2200f7c8381100be3b0288ceeb0a12a3e83977629",
}

STORE_FORMAT = 2
ZERO_MASS, UNIFORM, LEARNED = 0, 1, 2
STRENGTH_SAMPLES = 300_000
_BLOCK_BYTES = 1 << 24
# The certificates that macOS itself trusts. Python from python.org does not look there.
SYSTEM_CERTIFICATES = Path("/etc/ssl/cert.pem")


def data_dir() -> Path:
    default = Path(__file__).resolve().parent.parent / "data"
    return Path(os.environ.get("POKERBOT_DATA", default))


def source_dir(data: Path) -> Path:
    return data / f"cfr-nlhe-{COMMIT[:12]}"


def store_dir(data: Path) -> Path:
    return data / f"strategy-{RELEASE}"


def download_dir(data: Path) -> Path:
    return data / f"release-{RELEASE}"


def use_source(data: Path) -> None:
    """Make the downloaded project importable. Its top-level package is called `src`."""
    path = str(source_dir(data))
    if path not in sys.path:
        sys.path.append(path)


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def folder_sha256(folder: Path) -> str:
    """One hash for all files in a folder, leaving out what Python adds when it runs them."""
    digest = hashlib.sha256()
    names = {path.relative_to(folder).as_posix(): path for path in folder.rglob("*")
             if path.is_file() and "__pycache__" not in path.parts}
    for name, path in sorted(names.items()):
        digest.update(f"{file_sha256(path)}  {name}\n".encode())
    return digest.hexdigest()


def check_source(folder: Path) -> None:
    if folder_sha256(folder) != SOURCE_SHA256:
        raise ValueError(f"{folder} does not match the published code. Delete it and try again.")


def _open(url: str):
    """Open an address, always checking that the server is who it says it is."""
    context = ssl.create_default_context()
    try:
        context.load_verify_locations(SYSTEM_CERTIFICATES)
    except OSError:  # it is missing or damaged, so only Python's own certificates count
        pass
    return urllib.request.urlopen(url, context=context)


class _Progress:
    """Prints how much has been downloaded, all files together, at every half gigabyte."""

    STEP = 500_000_000

    def __init__(self):
        self._lock, self._bytes = Lock(), 0

    def add(self, count: int) -> None:
        with self._lock:
            before, self._bytes = self._bytes, self._bytes + count
            if before // self.STEP < self._bytes // self.STEP:
                print(f"  {self._bytes / 1e9:.1f} GB downloaded", flush=True)


def fetch_source(data: Path) -> None:
    target = source_dir(data)
    if target.is_dir():
        check_source(target)
        return
    url = f"https://codeload.github.com/{REPOSITORY}/tar.gz/{COMMIT}"
    with _open(url) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()))
    temporary = target.with_name(target.name + ".partial")
    shutil.rmtree(temporary, ignore_errors=True)
    archive.extractall(temporary, filter="data")
    (unpacked,) = temporary.iterdir()
    check_source(unpacked)
    unpacked.rename(target)
    temporary.rmdir()


def fetch_asset(folder: Path, name: str, progress: _Progress | None = None) -> None:
    url = f"https://github.com/{REPOSITORY}/releases/download/{RELEASE}/{name}"
    fetch(url, folder / name, SHA256[name], progress)


def fetch(url: str, path: Path, sha256: str, progress: _Progress | None = None) -> None:
    """Download a file, unless a good copy is there already."""
    if path.exists() and file_sha256(path) == sha256:
        return
    temporary = path.with_name(path.name + ".partial")
    with _open(url) as response, temporary.open("wb") as output:
        while block := response.read(1 << 20):
            output.write(block)
            if progress:
                progress.add(len(block))
    # A dropped connection looks like the end of the file, so only the checksum shows it.
    if file_sha256(temporary) != sha256:
        temporary.unlink()
        raise OSError(f"The download of {path.name} was cut off or damaged.")
    temporary.replace(path)


class _Joined(io.RawIOBase):
    """Reads several files one after another, as if they were one."""

    def __init__(self, paths):
        self._paths = list(paths)
        self._stream = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self._stream is None:
                if not self._paths:
                    return 0
                self._stream = self._paths.pop(0).open("rb")
            count = self._stream.readinto(buffer)
            if count:
                return count
            self._stream.close()
            self._stream = None


def _blocks(stream, room: Semaphore, stopped: Event):
    """Blocks of whole lines. Waiting for room keeps unread blocks from filling memory."""
    while True:
        room.acquire()
        if stopped.is_set() or not (block := stream.read(_BLOCK_BYTES)):
            return
        yield block + stream.readline()


def _parse(block: bytes):
    """Rows of (key, action names, probabilities, total weight, visits) as packed arrays.

    The visits are not kept, because nothing uses them.
    """
    keys, sizes, probabilities, states = bytearray(), [], [], bytearray()
    menu_ids: dict[tuple, int] = {}
    menus = bytearray()
    for line in block.splitlines():
        key, names, row, total, _ = orjson.loads(line)
        if len(key) != 32 or len(names) != len(row) or not names:
            raise ValueError("Malformed strategy row")
        keys += bytes.fromhex(key)
        menus.append(menu_ids.setdefault(tuple(names), len(menu_ids)))
        sizes.append(len(names))
        probabilities += row
        # A row that is still exactly uniform was visited but never learned anything.
        states.append(ZERO_MASS if not total else UNIFORM if min(row) == max(row) else LEARNED)
    values = np.array(probabilities, dtype="<f4")
    sizes = np.array(sizes, dtype="<u4")
    starts = (np.cumsum(sizes) - sizes).astype(np.int64)
    if values.min() < 0 or np.abs(np.add.reduceat(values.astype("f8"), starts) - 1).max() > 1e-5:
        raise ValueError("A strategy row does not add up to 1")
    return bytes(keys), list(menu_ids), bytes(menus), sizes, values, bytes(states)


def _check_header(line: bytes) -> None:
    header = orjson.loads(line)["checkpoint_header"]
    if header["abstraction"] != SCHEMA or header["table"]["stacks"] != [10_000, 10_000]:
        raise ValueError("The downloaded strategy is for a different game")


def _check_order(keys: bytes, last_key: bytes) -> bytes:
    """Keys must rise strictly, or lookups would miss rows. Returns the last key."""
    ordered = np.frombuffer(keys, dtype=">u8").reshape(-1, 2)
    high, low = ordered[:, 0], ordered[:, 1]
    rising = (high[1:] > high[:-1]) | ((high[1:] == high[:-1]) & (low[1:] > low[:-1]))
    if not rising.all() or keys[:16] <= last_key:
        raise ValueError("Strategy rows are not in order")
    return keys[-16:]


def convert(parts, target: Path, workers: int, expected_entries: int) -> dict:
    """Write the gzipped JSON rows as flat arrays that can be memory-mapped."""
    all_menus: dict[tuple, int] = {}
    entries = offset = 0
    last_key = b""
    counts = np.zeros(3, dtype=np.int64)
    names = ("keys", "menus", "offsets", "probabilities", "states")
    files = {name: (target / f"{name}.bin").open("wb") for name in names}
    room, stopped = Semaphore(4 * workers), Event()
    with gzip.open(io.BufferedReader(_Joined(parts), 1 << 20)) as stream, Pool(workers) as pool:
        _check_header(stream.readline())
        reading = _blocks(stream, room, stopped)
        try:
            for keys, menus, menu, sizes, values, states in pool.imap(_parse, reading):
                room.release()
                last_key = _check_order(keys, last_key)
                ids = np.array([all_menus.setdefault(m, len(all_menus)) for m in menus], "u1")
                offsets = offset + np.cumsum(sizes, dtype=np.int64) - sizes
                files["keys"].write(keys)
                files["menus"].write(ids[np.frombuffer(menu, dtype="u1")].tobytes())
                files["offsets"].write(offsets.astype("<u4").tobytes())
                files["probabilities"].write(values.tobytes())
                files["states"].write(states)
                counts += np.bincount(np.frombuffer(states, dtype="u1"), minlength=3)
                entries += len(sizes)
                offset += len(values)
        finally:
            # After an error the pool still waits for its reading thread, so let that finish.
            stopped.set()
            room.release()
    for file in files.values():
        file.close()
    if entries != expected_entries or offset >= 1 << 32:
        raise ValueError(f"Expected {expected_entries} strategy rows but read {entries}")
    return {"entries": entries, "menus": [list(m) for m in all_menus],
            "never_reached": int(counts[ZERO_MASS]), "never_learned": int(counts[UNIFORM]),
            "learned": int(counts[LEARNED])}


def _strengths(job):
    """Average share of the pot each card class wins against a random hand."""
    data, street = job
    if street != "preflop":
        bucket = load_card_tables(data)
    rng = Random(f"strength-{street}")
    size = BOARD_SIZE[street]
    totals = defaultdict(lambda: [0.0, 0])
    for _ in range(STRENGTH_SAMPLES):
        cards = tuple(rng.sample(DECK, 9))
        hole, rival, board = cards[:2], cards[2:4], cards[4:]
        name = preflop_class(hole) if not size else bucket(hole, board[:size])
        total = totals[name]
        total[0] += (compare(hole, rival, board) + 1) / 2
        total[1] += 1
    return street, {str(name): won / count for name, (won, count) in totals.items()}


def load_card_tables(data: Path):
    """The project's lookup from (hole cards, board) to one of 50 strength groups."""
    use_source(data)
    from src.blueprint.equity_buckets import STREETS, BucketTable

    tables = {street: BucketTable(download_dir(data) / f"{street}-k50.bin")
              for street in STREETS.values()}
    return lambda hole, board: tables[STREETS[len(board)]].bucket(hole, board)


def prepare(data: Path, workers: int) -> None:
    target = store_dir(data)
    if (target / "meta.json").exists():
        print(f"The strategy is ready in {target}")
        return
    downloads = download_dir(data)
    downloads.mkdir(parents=True, exist_ok=True)
    print("Downloading about 4.6 GB and checking it...", flush=True)
    fetch_source(data)
    progress = _Progress()
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name: fetch_asset(downloads, name, progress), SHA256))
    temporary = target.with_name(target.name + ".partial")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir()
    print("Converting it for fast lookups...", flush=True)
    meta = {"format": STORE_FORMAT, "release": RELEASE, "schema": SCHEMA}
    meta |= convert([downloads / name for name in MODEL_PARTS], temporary, workers, ENTRIES)
    with Pool(min(workers, 4)) as pool:
        meta["strength"] = dict(pool.map(_strengths, [(data, street) for street in BOARD_SIZE]))
    (temporary / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    temporary.rename(target)
    print(f"The strategy is ready in {target}")


def describe_error(error: Exception) -> str:
    """What went wrong and what to do about it."""
    if isinstance(getattr(error, "reason", None), ssl.SSLCertVerificationError):
        return ("Python has no certificates to check the download server with. If your Python is "
                "from python.org, open its folder in Applications (such as Python 3.12), "
                "double-click `Install Certificates.command`, and run this command again.")
    if isinstance(error, ValueError):  # these say what to do themselves
        return str(error)
    return f"{error}\nRun this command again to go on. Files that are complete are kept."


def main():
    parser = argparse.ArgumentParser(description="Download and prepare the published strategy.",
                                     epilog="Set POKERBOT_DATA to keep it in another folder.")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--code-only", action="store_true",
                        help="only download the project's code, which the tests need")
    args = parser.parse_args()
    try:
        if args.code_only:
            data_dir().mkdir(parents=True, exist_ok=True)
            fetch_source(data_dir())
        else:
            prepare(data_dir(), args.workers)
    except (OSError, ValueError, HTTPException) as error:
        parser.exit(1, f"The strategy is not ready yet. {describe_error(error)}\n")


if __name__ == "__main__":
    main()

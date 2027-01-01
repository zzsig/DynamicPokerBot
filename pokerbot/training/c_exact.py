"""The part in C that values one flop, and the tables that it shares with Python.

Everything here must match `_exact.c`, which says what the numbers mean.
"""

import ctypes

import numpy as np

from pokerbot.shared.native import array, check, find_part, open_library, pointer, whole

ACTS, FOLDED, SHOWDOWN = range(3)
TOO_SMALL, NO_GROUP = -1, 0  # how `exact_flop` can end without a result
_WHOLE = ("kind", "street", "player", "child", "count", "slot", "amount", "raise")
ROW = np.dtype([*((name, "<i8") for name in _WHOLE), ("call_from", "<f8")])


class Job(ctypes.Structure):
    """What the C part works on: the same as `Job` there."""

    _fields_ = [
        ("rows", pointer), ("row_count", whole), ("me", whole), ("best_from", whole),
        ("raise_from", ctypes.c_double), ("shares", pointer * 4 * 2), ("groups", whole * 4),
        ("starts", pointer), ("start_count", whole), ("flop", pointer),
        ("flop_suits", pointer), ("flop_suit_count", whole), ("turn_count", whole),
        ("turns", pointer), ("turn_groups", pointer), ("turn_suits", pointer),
        ("turn_suit_starts", pointer), ("turn_weights", pointer), ("rivers", pointer),
        ("river_starts", pointer), ("river_weights", pointer), ("river_groups", pointer),
    ]


def load_library(path: str | None) -> ctypes.CDLL | None:
    library = open_library(path, "exact_job_size", Job)
    if library is None:
        return None
    table, numbers = array(np.float32), array(np.int64)
    library.exact_spots.argtypes = [array(ROW), whole, numbers, whole, numbers]
    library.exact_spots.restype = whole
    library.exact_space.argtypes = [whole]
    library.exact_space.restype = whole
    library.exact_flop.argtypes = [ctypes.POINTER(Job), table, table, whole, pointer]
    library.exact_shares.argtypes = [array("<i4"), whole, numbers, numbers, whole, numbers, whole,
                                     table]
    library.exact_hand_value.argtypes = [numbers, whole]
    return library


_library = load_library(find_part("training._exact"))


def c_functions() -> ctypes.CDLL:
    """The functions in C. Raises an error that explains what to do if they are missing."""
    check(_library)
    return _library

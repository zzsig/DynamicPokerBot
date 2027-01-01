"""The trainer's part in C, and the tables that it shares with Python.

Everything here must match `trainer/types.h`, which says what the numbers mean.
"""

import ctypes

import numpy as np

from pokerbot.shared.native import array, check, find_part, open_library, pointer, whole

LANES = 16
MOST_ACTIONS = 8
CLASSES = 169
FLOP_HANDS = 1176
HANDS = 1081
BINS = 16
FOLDS, SHOWS, GOES_ON, NEXT_STREET = 1, 2, 4, 8
ALL_IN, ENDED = -1, -2
SPOT = np.dtype([("player", "<i4"), ("count", "<i4"), ("act", "<i4"), ("batch", "<i4")])
ACT = np.dtype([("amount", "<f4", LANES), ("even", "<f4", LANES), ("first", "<i8"),
                ("width", "<i4"), ("kinds", "<i4"), ("child", "<i4"), ("links", "<i4"),
                ("pad", "V40")])
LINK = np.dtype([("from", "<i4", LANES), ("mask", "<i4", LANES), ("to", "<i4", LANES),
                 ("to_mask", "<i4", LANES), ("act", "<i4"), ("spot", "<i4"), ("batch", "<i4"),
                 ("pad", "V52")])
BATCH = np.dtype([("amounts", "<f4", (2, LANES)), ("root", "<i4"), ("kids", "<i4"),
                  ("kid_count", "<i4"), ("links", "<i4"), ("link_count", "<i4"), ("pad", "V44")])
EARLY = np.dtype([("player", "<i4"), ("count", "<i4"), ("first", "<i4"), ("child", "<i4"),
                  ("place", "<i4")])


class Street(ctypes.Structure):
    _fields_ = [(name, pointer) for name in ("spots", "acts", "batches", "links", "act_links",
                                              "regrets", "played")]
    _fields_ += [(name, whole) for name in ("width", "groups", "spot_count", "batch_count")]


class Job(ctypes.Structure):
    """What the C part works on: the same as `Job` there."""

    _fields_ = [("street", Street * 4), ("early", pointer), ("early_count", whole)]
    _fields_ += [(name, pointer) for name in (
        "preflop_groups", "flop_groups", "flop_starts", "turn_groups", "river_groups", "turns",
        "suits", "flops", "ends", "flop_chances", "flop_steps")]
    _fields_ += [(name, ctypes.c_double) for name in ("fade", "least", "below")]


def load_library(path: str | None) -> ctypes.CDLL | None:
    library = open_library(path, "all_hands_job_size", Job)
    # Parts built before 2027 have the same `Job`, but not this function.
    if not hasattr(library, "all_hands_number"):
        return None
    job = ctypes.POINTER(Job)
    library.all_hands_room.argtypes = [job]
    library.all_hands_room.restype = whole
    library.all_hands_run.argtypes = [job, array(np.int32), array(np.float32), whole,
                                      ctypes.POINTER(whole), pointer, pointer, array(np.float64)]
    library.all_hands_run.restype = None
    library.all_hands_ends.argtypes = [array(np.uint8), pointer]
    library.all_hands_ends.restype = None
    library.all_hands_copy.argtypes = [job, ctypes.c_int32, ctypes.c_int32, ctypes.c_float]
    library.all_hands_copy.restype = None
    library.all_hands_number.argtypes = [array(np.uint8), whole, whole, array(np.int32)]
    library.all_hands_number.restype = whole
    return library


_library = load_library(find_part("training._all_hands"))


def c_functions() -> ctypes.CDLL:
    """The functions in C. Raises an error that explains what to do if they are missing."""
    check(_library)
    return _library

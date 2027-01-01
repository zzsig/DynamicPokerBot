"""Opens the parts that are written in C, which setup.py builds."""

import ctypes
import importlib.util

import numpy as np

pointer, whole = ctypes.c_void_p, ctypes.c_int64


def array(dtype):
    """The type of an argument that is a table stored row by row."""
    return np.ctypeslib.ndpointer(dtype, flags="C_CONTIGUOUS")


def find_part(name: str) -> str | None:
    """Where the built C part is, for example of `training._exact`."""
    found = importlib.util.find_spec(f"pokerbot.{name}")
    return found.origin if found else None


def open_library(path: str | None, size: str, job) -> ctypes.CDLL | None:
    """A compiled C part, or None if it is missing or its function `size` tells that it was built
    for another layout of `job`."""
    if path is None:
        return None
    library = ctypes.CDLL(path)
    function = getattr(library, size, None)
    if function is None:
        return None
    function.restype = whole
    return library if function() == ctypes.sizeof(job) else None


def check(library: ctypes.CDLL | None) -> None:
    """Raise an error that says what to do if a C part could not be opened."""
    if library is None:
        raise RuntimeError("A C part of pokerbot is missing or out of date. Install a C compiler "
                           "and run `pip install -e .` again")


def point_to(arrays: dict) -> dict:
    """Where each array, or None, is in memory. Keep the arrays as long as the C part uses them."""
    return {name: None if array is None else array.ctypes.data for name, array in arrays.items()}

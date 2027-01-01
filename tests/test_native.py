"""The parts in C are only used if they fit the Python code."""

import ctypes
import ctypes.util

import numpy as np
import pytest

from pokerbot.shared import native
from pokerbot.solving import flop, solver
from pokerbot.training import all_hands, c_exact, c_trainer, tree

PARTS = [(c_trainer, "training._all_hands", "Job"), (c_exact, "training._exact", "Job"),
         (flop, "solving._flop", "_Problem"), (solver, "solving._solver", "_Problem")]


@pytest.mark.parametrize("module, name, job", PARTS)
def test_a_missing_or_outdated_part_is_not_used(monkeypatch, module, name, job):
    path = native.find_part(name)
    assert module.load_library(path)
    assert module.load_library(native.find_part("solving._no_such_part")) is None
    assert module.load_library(ctypes.util.find_library("c")) is None  # without our functions

    class Changed(ctypes.Structure):
        _fields_ = [*getattr(module, job)._fields_, ("new", ctypes.c_int64)]

    monkeypatch.setattr(module, job, Changed)
    assert module.load_library(path) is None


def test_a_trainer_that_cannot_number_the_river_is_outdated(monkeypatch):
    monkeypatch.setattr(c_trainer, "open_library", lambda *_: object())
    assert c_trainer.load_library("old") is None


@pytest.mark.parametrize("module, start", [
    (c_trainer, lambda: all_hands.Training("folder")),
    (c_exact, lambda: tree.Tree(None)),
    (flop, lambda: flop.FlopSolution((), None, None, 1)),
    (solver, lambda: solver.Solution((), None, None, 1))])
def test_a_missing_part_is_explained(monkeypatch, module, start):
    monkeypatch.setattr(module, "_library", None)
    with pytest.raises(RuntimeError, match="C compiler"):
        start()


def test_only_tables_stored_row_by_row_are_passed_on():
    table = np.zeros((2, 3))
    native.array(float).from_param(table)
    for other in (table.T, table[:, :2], table.astype(int)):
        with pytest.raises(TypeError):
            native.array(float).from_param(other)

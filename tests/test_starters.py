"""The files directly in `pokerbot`: each only starts a command, whose code is in one of the folders."""

import importlib
import runpy
import sys
from pathlib import Path

import pytest

import pokerbot

FOLDER = Path(pokerbot.__file__).parent
STARTERS = sorted(path.stem for path in FOLDER.glob("*.py") if path.stem != "__init__")


def start(monkeypatch, name, *args):
    """What `python -m pokerbot.NAME` does, or `python -m pokerbot` for `__main__`."""
    monkeypatch.setattr(sys, "argv", [name, *args])
    runpy.run_path(str(FOLDER / f"{name}.py"), run_name="__main__")


def code_of(name):
    return importlib.import_module(importlib.import_module(f"pokerbot.{name}").main.__module__)


def test_every_command_has_a_starter():
    assert STARTERS == sorted([
        "__main__", "all_hands", "baseline", "calibrate", "depths", "download", "exact", "games", "play",
        "pushfold", "score", "sessions", "slumbot", "turns"])


@pytest.mark.parametrize("name", STARTERS)
def test_a_starter_runs_its_command(monkeypatch, capsys, name):
    with pytest.raises(SystemExit) as done:
        start(monkeypatch, name, "--help")
    assert not done.value.code and capsys.readouterr().out.startswith("usage: ")


@pytest.mark.parametrize("name", STARTERS)
def test_a_starter_names_the_file_with_its_code(name):
    path = Path(code_of(name).__file__).relative_to(FOLDER)
    starter = (FOLDER / f"{name}.py").read_text()
    assert f"`{path.as_posix()}`" in starter and len(starter.splitlines()) <= 15


@pytest.mark.parametrize("name, error", [
    (name, error) for name, errors in {
        "__main__": [FileNotFoundError], "calibrate": [FileNotFoundError], "games": [FileNotFoundError],
        "sessions": [FileNotFoundError], "score": [FileNotFoundError, ValueError],
        "exact": [FileNotFoundError, RuntimeError, ValueError],
        "all_hands": [FileNotFoundError, MemoryError, RuntimeError, ValueError]}.items()
    for error in errors])
def test_an_expected_error_ends_with_its_message_alone(monkeypatch, name, error):
    def fail():
        raise error("what to do")

    monkeypatch.setattr(code_of(name), "main", fail)
    with pytest.raises(SystemExit, match="what to do"):
        start(monkeypatch, name)


def test_training_can_be_stopped(monkeypatch):
    def stop():
        raise KeyboardInterrupt

    monkeypatch.setattr(code_of("all_hands"), "main", stop)
    with pytest.raises(SystemExit, match="last saved stage is complete"):
        start(monkeypatch, "all_hands")


def test_folders_say_what_they_are_for():
    folders = [path.parent for path in FOLDER.glob("*/*.py")]
    assert folders and all((folder / "__init__.py").read_text().startswith('"""') for folder in folders)

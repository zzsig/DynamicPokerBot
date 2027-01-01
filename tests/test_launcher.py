"""The file to double-click on a Mac. A stand-in for Python shows what it would start."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pokerbot.page.server import PAGE

LAUNCHER = Path(__file__).parents[1] / "Play Poker.command"
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs a Mac or Linux")


# What the stand-in for Python does when the launcher asks whether the solver is there.
SOLVER_READY = '[ "$1" = -c ] && exit 0'


def write_command(file: Path, script: str) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(f"#!/bin/sh\n{script}\n")
    file.chmod(0o755)


@pytest.fixture
def project(tmp_path):
    """A project folder, with a space in its name, that is set up but where nothing runs yet."""
    folder = tmp_path / "Poker Bot"
    (folder / "pokerbot").mkdir(parents=True)
    (folder / "pokerbot" / "play.py").touch()
    shutil.copy(LAUNCHER, folder)
    write_command(folder / ".venv/bin/python", f'''{SOLVER_READY}
echo "$@" > started; pwd -P >> started''')
    write_command(tmp_path / "bin/curl", "exit 7")  # nothing answers
    write_command(tmp_path / "bin/open", f'echo "$@" >> "{tmp_path}/opened"')
    return folder


def start(project: Path) -> subprocess.Popen:
    """Run the launcher as Terminal does: from another folder, by its full path."""
    path = f"{project.parent / 'bin'}{os.pathsep}{os.environ['PATH']}"
    return subprocess.Popen([project / LAUNCHER.name], cwd="/", env=os.environ | {"PATH": path},
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)


def double_click(project: Path) -> subprocess.CompletedProcess:
    """Run the launcher to its end, with Return pressed if it asks for that."""
    process = start(project)
    output, errors = process.communicate("\n", timeout=30)
    return subprocess.CompletedProcess(process.args, process.returncode, output, errors)


def test_it_starts_the_bot_from_the_project_folder(project):
    result = double_click(project)
    assert result.returncode == 0 and result.stderr == ""
    assert (project / "started").read_text().splitlines() == ["-m pokerbot.play",
                                                              str(project.resolve())]
    assert "Keep this window open" in result.stdout
    assert not (project.parent / "opened").exists()  # the bot opens its own page


def test_a_running_bot_is_opened_again_instead_of_started_twice(project):
    write_command(project.parent / "bin/curl", f'cat "{PAGE}"')
    result = double_click(project)
    assert result.returncode == 0 and "already running" in result.stdout
    assert (project.parent / "opened").read_text() == "http://127.0.0.1:8000\n"
    assert not (project / "started").exists()


def test_another_page_at_the_same_address_is_not_taken_for_the_bot(project):
    write_command(project.parent / "bin/curl", "echo '<title>Something else</title>'")
    double_click(project)
    assert (project / "started").exists() and not (project.parent / "opened").exists()


def test_the_check_for_a_running_bot_skips_proxies_and_does_not_hang(project):
    write_command(project.parent / "bin/curl", f'printf "%s\\n" "$@" > "{project.parent}/asked"')
    double_click(project)
    asked = (project.parent / "asked").read_text().splitlines()
    assert asked[asked.index("--noproxy") + 1] == "*"
    assert 0 < int(asked[asked.index("--max-time") + 1]) <= 10


def test_without_the_setup_it_points_to_the_steps(project):
    shutil.rmtree(project / ".venv")
    result = double_click(project)
    assert result.returncode == 1 and "README.md" in result.stdout


def test_a_copy_in_another_folder_says_to_move_it_back(project):
    (project / "pokerbot" / "play.py").unlink()
    result = double_click(project)
    assert result.returncode == 1 and "Make Alias" in result.stdout
    assert not (project / "started").exists()


def test_when_the_bot_fails_its_message_stays_on_screen(project):
    write_command(project / ".venv/bin/python", f"{SOLVER_READY}\necho Run the setup first; exit 1")
    result = double_click(project)
    assert result.returncode == 1
    assert result.stdout.index("Run the setup first") < result.stdout.index("The lines above")


def test_a_missing_solver_is_built_before_the_start(project):
    write_command(project / ".venv/bin/python", """
echo "$@" >> asked
[ "$1" = -c ] && { [ -e built ]; exit; }
[ "$2" = pip ] && touch built
exit 0""")
    result = double_click(project)
    asked = (project / "asked").read_text().splitlines()
    assert result.returncode == 0 and "Finishing an update" in result.stdout
    assert [line.split()[:2] for line in asked] == [
        ["-c", "from"], ["-m", "pip"], ["-c", "from"], ["-m", "pokerbot.play"]]
    assert asked[1].endswith("-e .")


def test_without_a_compiler_it_says_how_to_get_one(project):
    write_command(project / ".venv/bin/python", 'echo "$@" >> asked; [ "$1" != -c ]')
    result = double_click(project)
    assert result.returncode == 1 and "xcode-select --install" in result.stdout
    assert "pokerbot.play" not in (project / "asked").read_text()


def test_an_update_that_fails_stops_with_its_message(project):
    write_command(project / ".venv/bin/python", "echo no internet; exit 1")
    result = double_click(project)
    assert result.returncode == 1 and "The update did not finish" in result.stdout
    assert result.stdout.index("no internet") < result.stdout.index("The update did not finish")


def test_the_real_check_for_the_solver(monkeypatch):
    (check,) = {line.split('"')[1] for line in LAUNCHER.read_text().splitlines()
                if '-c "' in line}
    exec(check)
    for part in ("solver", "flop"):
        with monkeypatch.context() as patch:
            patch.setattr(f"pokerbot.solving.{part}._library", None)
            with pytest.raises(RuntimeError):
                exec(check)


def test_the_window_waits_until_return_is_pressed(project):
    write_command(project / ".venv/bin/python", f"{SOLVER_READY}\nexit 1")
    process = start(project)
    while "Press Return" not in process.stdout.readline():
        assert process.poll() is None
    with pytest.raises(subprocess.TimeoutExpired):
        process.wait(timeout=1)
    process.communicate("\n", timeout=30)
    assert process.returncode == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="needs a Mac")
def test_a_mac_runs_it_on_a_double_click(project):
    subprocess.run(["/usr/bin/open", project / LAUNCHER.name], check=True, timeout=30)
    for _ in range(60):
        if (project / "started").exists():
            return
        time.sleep(1)
    pytest.fail("Terminal did not run it")

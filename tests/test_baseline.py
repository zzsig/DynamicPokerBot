import gzip
import importlib.util
import io
import json
import os
import re
import runpy
import ssl
import subprocess
import sys
import tarfile
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import URLError

import pytest

import pokerbot
from conftest import write_model
from pokerbot.strategies import baseline

NAMES = ["check", "min"]
# A made-up certificate that no server uses. Its key was thrown away.
CERTIFICATE = """\
-----BEGIN CERTIFICATE-----
MIIBfjCCASWgAwIBAgIUVVE81tvnYZUbfrPBJAsCRH1+l54wCgYIKoZIzj0EAwIw
FDESMBAGA1UEAwwJVGVzdCBvbmx5MCAXDTI2MTIyMzE5MzIzNloYDzIxMjYxMTI5
MTkzMjM2WjAUMRIwEAYDVQQDDAlUZXN0IG9ubHkwWTATBgcqhkjOPQIBBggqhkjO
PQMBBwNCAARET8FnU+rswWxM4GfalISqtpT6HjSaVYKTiHNQDiKzheEecDE5oHTo
0eLSgo4J08R8yfqlqdOBafTCh0Vz+ybAo1MwUTAdBgNVHQ4EFgQUYcCl3kN0qvDk
xGxELfjLqSeYmmYwHwYDVR0jBBgwFoAUYcCl3kN0qvDkxGxELfjLqSeYmmYwDwYD
VR0TAQH/BAUwAwEB/zAKBggqhkjOPQQDAgNHADBEAiBFuvLEoUAbWXMzo30fzZ+m
FMZ/49QZgYetLwCxMESBHQIgaJiZrts5mLohYI+Qkb8QeZ9S9VpJM6UUM74UUA0F
sNs=
-----END CERTIFICATE-----
"""


def row(key, values, total=1.0):
    return [f"{key:032x}", NAMES, values, total, 1]


def convert(tmp_path, rows, expected=None):
    write_model(tmp_path / "model.gz", rows)
    store = tmp_path / "store"
    store.mkdir()
    parts = [tmp_path / "model.gz"]
    return baseline.convert(parts, store, 1, len(rows) if expected is None else expected), store


def test_rows_survive_conversion(tmp_path):
    from pokerbot.strategies.strategy import Rows

    # A key that ends in zero bytes and two keys that differ only in the last byte.
    rows = [row(5 << 64, [0.25, 0.75]), row(7, [0.5, 0.5]), row(8, [0.5, 0.5], total=0.0)]
    meta, store = convert(tmp_path, rows)
    assert (meta["learned"], meta["never_learned"], meta["never_reached"]) == (1, 1, 1)
    stored = Rows(store, meta)
    assert len(stored) == 3
    assert stored.find(f"{5 << 64:032x}") == (("check", "min"), [0.25, 0.75], baseline.LEARNED)
    assert stored.find(f"{7:032x}")[2] == baseline.UNIFORM
    assert stored.find(f"{8:032x}")[2] == baseline.ZERO_MASS
    for absent in (0, 6, 9, 5 << 72, 2**128 - 1):
        assert stored.find(f"{absent:032x}") is None


def test_every_row_survives_across_blocks(tmp_path, monkeypatch):
    from pokerbot.strategies.strategy import Rows

    monkeypatch.setattr(baseline, "_BLOCK_BYTES", 500)
    rows = [row(n * 977, [n / 1000, 1 - n / 1000]) for n in range(1, 400)]
    meta, store = convert(tmp_path, rows)
    stored = Rows(store, meta)
    for key, names, values, *_ in rows:
        assert stored.find(key)[1] == pytest.approx(values, abs=1e-7)


def test_wrong_row_count_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Expected 2"):
        convert(tmp_path, [row(1, [0.5, 0.5])], expected=2)


@pytest.mark.parametrize("bad", [row(3, [0.5, 0.6]), row(3, [1.5, -0.5]), row(3, [1.0]),
                                 row(1, [0.5, 0.5])])
def test_bad_rows_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        convert(tmp_path, [row(1, [0.5, 0.5]), bad])


def test_a_strategy_for_another_game_is_refused():
    header = {"checkpoint_header": {"abstraction": baseline.SCHEMA,
                                    "table": {"stacks": [20_000, 20_000]}}}
    with pytest.raises(ValueError, match="different game"):
        baseline._check_header(json.dumps(header).encode())


def test_split_files_read_as_one(tmp_path):
    packed = gzip.compress(b"some text\n" * 1000)
    paths = []
    for i, start in enumerate(range(0, len(packed), 20)):
        paths.append(tmp_path / str(i))
        paths[-1].write_bytes(packed[start:start + 20])
    with gzip.open(io.BufferedReader(baseline._Joined(paths))) as stream:
        assert stream.read() == b"some text\n" * 1000


def test_running_again_repairs_a_download_that_was_cut_off(tmp_path, monkeypatch):
    content = b"card table"
    monkeypatch.setitem(baseline.SHA256, "x.bin", baseline.hashlib.sha256(content).hexdigest())
    answers = [content[:4], content]
    monkeypatch.setattr(baseline.urllib.request, "urlopen",
                        lambda url, context: io.BytesIO(answers.pop(0)))
    with pytest.raises(OSError, match="x.bin was cut off"):
        baseline.fetch_asset(tmp_path, "x.bin")
    assert not list(tmp_path.iterdir())
    (tmp_path / "x.bin").write_bytes(content[:4])  # as an earlier version left it
    baseline.fetch_asset(tmp_path, "x.bin")
    assert [path.read_bytes() for path in tmp_path.iterdir()] == [content]


def test_download_is_saved_and_checked(tmp_path, monkeypatch):
    content = b"card table"
    monkeypatch.setitem(baseline.SHA256, "x.bin", baseline.hashlib.sha256(content).hexdigest())
    asked = []

    def fake_open(url, context):
        assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
        asked.append(url)
        return io.BytesIO(content)

    monkeypatch.setattr(baseline.urllib.request, "urlopen", fake_open)
    progress = baseline._Progress()
    baseline.fetch_asset(tmp_path, "x.bin", progress)
    assert progress._bytes == len(content)
    baseline.fetch_asset(tmp_path, "x.bin", progress)  # already there, so it is not fetched again
    assert (tmp_path / "x.bin").read_bytes() == content and len(asked) == 1
    assert asked[0].endswith("/releases/download/v0.5.3/x.bin")


def trusted_certificates(monkeypatch, system_file):
    """How many certificates a download trusts, on a Python that has none of its own."""
    contexts = []
    monkeypatch.setenv("SSL_CERT_FILE", "/nowhere")
    monkeypatch.setenv("SSL_CERT_DIR", "/nowhere")
    monkeypatch.setattr(baseline, "SYSTEM_CERTIFICATES", system_file)
    monkeypatch.setattr(baseline.urllib.request, "urlopen",
                        lambda url, context: contexts.append(context))
    baseline._open("https://example.com")
    (context,) = contexts
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    return context.cert_store_stats()["x509"]


def test_the_systems_certificates_are_used(monkeypatch, tmp_path):
    file = tmp_path / "cert.pem"
    assert trusted_certificates(monkeypatch, file) == 0
    file.write_text("damaged")
    assert trusted_certificates(monkeypatch, file) == 0
    file.write_text(CERTIFICATE)
    assert trusted_certificates(monkeypatch, file) == 1


@pytest.mark.parametrize("error, advice", [
    (URLError(ssl.SSLCertVerificationError("verify failed")), "Install Certificates.command"),
    (URLError("no network"), "no network.*\n?.*Run this command again"),
    (IncompleteRead(b"half", 4), "IncompleteRead.*\n.*Run this command again"),
    (OSError(28, "No space left on device"), "No space left"),
    (ValueError("x.bin does not match. Delete it"), "x.bin does not match. Delete it"),
])
@pytest.mark.parametrize("options", [[], ["--code-only"]])
def test_a_failed_download_says_what_to_do(monkeypatch, tmp_path, capsys, error, advice, options):
    def fail(data):
        raise error

    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    monkeypatch.setattr(baseline, "fetch_source", fail)
    monkeypatch.setattr(sys, "argv", ["baseline", *options])
    with pytest.raises(SystemExit) as stopped:
        baseline.main()
    assert stopped.value.code == 1
    message = capsys.readouterr().err
    assert re.search(advice, message) and "Traceback" not in message


def test_the_data_folder_is_next_to_the_package_unless_told_otherwise(monkeypatch, tmp_path):
    monkeypatch.delenv("POKERBOT_DATA", raising=False)
    assert baseline.data_dir() == Path(pokerbot.__file__).resolve().parent.parent / "data"
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path))
    assert baseline.data_dir() == tmp_path


def test_progress_is_printed_at_every_step(capsys):
    progress = baseline._Progress()
    for _ in range(12):
        progress.add(100_000_000)
    assert capsys.readouterr().out == "  0.5 GB downloaded\n  1.0 GB downloaded\n"


def run_module(name, *python_options, arguments=(), **environment):
    folder = Path(__file__).resolve().parent.parent
    return subprocess.run([sys.executable, *python_options, "-m", name, *arguments], cwd=folder, text=True,
                          capture_output=True, env={**os.environ, **environment})


@pytest.mark.parametrize("name", ["pokerbot.baseline", "pokerbot.calibrate", "pokerbot.download",
                                  "pokerbot.play"])
def test_missing_libraries_are_explained(name):
    done = run_module(name, "-S")  # without installed libraries, as outside the environment
    assert done.returncode == 1
    assert "source .venv/bin/activate" in done.stderr and "Traceback" not in done.stderr


@pytest.mark.parametrize("missing", ["eval7", "numpy", "orjson"])
def test_one_missing_library_is_enough_to_stop(monkeypatch, missing):
    find = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name: None if name == missing else find(name))
    with pytest.raises(SystemExit, match="libraries are missing"):
        runpy.run_path(pokerbot.__file__)


def test_calibrating_before_the_download_is_explained(tmp_path):
    done = run_module("pokerbot.calibrate", POKERBOT_DATA=str(tmp_path))
    assert done.returncode == 1
    assert "python -m pokerbot.download" in done.stderr and "Traceback" not in done.stderr
    done = run_module("pokerbot.calibrate", arguments=["--published"],
                      POKERBOT_DATA=str(tmp_path))
    assert done.returncode == 1
    assert "python -m pokerbot.baseline" in done.stderr and "Traceback" not in done.stderr


def test_source_is_unpacked_once(tmp_path, monkeypatch):
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as archive:
        info = tarfile.TarInfo("project-123/src/hello.py")
        info.size = 2
        archive.addfile(info, io.BytesIO(b"#\n"))
    monkeypatch.setattr(baseline.urllib.request, "urlopen",
                        lambda url, context: io.BytesIO(packed.getvalue()))
    with pytest.raises(ValueError, match="does not match"):
        baseline.fetch_source(tmp_path)
    assert not baseline.source_dir(tmp_path).exists()  # nothing that could be run by mistake
    project = tmp_path / "expected" / "src"
    project.mkdir(parents=True)
    (project / "hello.py").write_text("#\n")
    monkeypatch.setattr(baseline, "SOURCE_SHA256", baseline.folder_sha256(project.parent))
    baseline.fetch_source(tmp_path)
    assert (baseline.source_dir(tmp_path) / "src" / "hello.py").read_text() == "#\n"
    monkeypatch.setattr(baseline.urllib.request, "urlopen", None)
    baseline.fetch_source(tmp_path)
    (baseline.source_dir(tmp_path) / "src" / "extra.py").write_text("")
    with pytest.raises(ValueError, match="does not match"):
        baseline.fetch_source(tmp_path)


def test_folder_hash_notices_every_change_but_not_pythons_own_files(tmp_path):
    (tmp_path / "a.py").write_text("1")
    first = baseline.folder_sha256(tmp_path)
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_text("x")
    assert baseline.folder_sha256(tmp_path) == first
    (tmp_path / "a.py").rename(tmp_path / "b.py")
    renamed = baseline.folder_sha256(tmp_path)
    (tmp_path / "b.py").write_text("2")
    assert len({first, renamed, baseline.folder_sha256(tmp_path)}) == 3


def test_the_real_project_code_is_the_expected_one(project_code):
    baseline.check_source(baseline.source_dir(baseline.data_dir()))


def test_preflop_strengths_are_sensible(monkeypatch):
    monkeypatch.setattr(baseline, "STRENGTH_SAMPLES", 40_000)
    street, table = baseline._strengths((None, "preflop"))
    assert street == "preflop" and len(table) == 169
    assert table["AA"] > table["77"] > table["72o"]
    assert table["AA"] == pytest.approx(0.85, abs=0.08)


@pytest.mark.parametrize("street, size", [("flop", 3), ("turn", 4), ("river", 5)])
def test_later_street_strengths_use_that_streets_board(monkeypatch, street, size):
    from pokerbot.game.cards import hand_value

    def pair_or_better(hole, board):
        assert len(board) == size
        return int(hand_value(hole + board) >= hand_value(("2c", "2d", "3h", "4s", "5c")))

    monkeypatch.setattr(baseline, "load_card_tables", lambda data: pair_or_better)
    monkeypatch.setattr(baseline, "STRENGTH_SAMPLES", 5000)
    name, table = baseline._strengths((None, street))
    assert name == street and set(table) == {"0", "1"} and table["1"] > table["0"] + 0.1


def test_card_tables_are_read_by_street(project_code, tmp_path):
    from src.blueprint.equity_buckets import class_key, write_table

    folder = baseline.download_dir(tmp_path)
    folder.mkdir()
    hole, board = ("As", "Kd"), ("2c", "7d", "9h", "Js", "3c")
    for group, (street, size) in enumerate((("flop", 3), ("turn", 4), ("river", 5)), 10):
        write_table(folder / f"{street}-k50.bin", street, 50,
                    {class_key(hole, board[:size]): group})
    bucket = baseline.load_card_tables(tmp_path)
    assert [bucket(hole, board[:size]) for size in (3, 4, 5)] == [10, 11, 12]
    # Swapping suits throughout changes nothing.
    assert bucket(("Ah", "Kd"), ("2c", "7d", "9s")) == 10


def test_prepare_builds_a_strategy_that_loads(project_code, tmp_path, monkeypatch, capsys):
    from pokerbot.strategies.strategy import GtoStrategy

    fetched = []
    monkeypatch.setattr(baseline, "fetch_source", lambda data: fetched.append("code"))
    monkeypatch.setattr(baseline, "fetch_asset", lambda folder, name, progress: fetched.append(name))
    monkeypatch.setattr(baseline, "MODEL_PARTS", ("model.gz",))
    monkeypatch.setattr(baseline, "ENTRIES", 2)
    monkeypatch.setattr(baseline, "STRENGTH_SAMPLES", 2000)
    monkeypatch.setattr(baseline, "load_card_tables",
                        lambda data: lambda hole, board: len(set(hole + board)) % 50)
    downloads = baseline.download_dir(tmp_path)
    downloads.mkdir()
    write_model(downloads / "model.gz", [row(1, [0.2, 0.8]), row(2, [0.5, 0.5])])
    # Something left over from an interrupted run must not get in the way.
    (tmp_path / (baseline.store_dir(tmp_path).name + ".partial")).mkdir()
    baseline.prepare(tmp_path, 1)
    assert set(fetched) == {"code", *baseline.SHA256}
    strategy = GtoStrategy(tmp_path)
    assert strategy.rows.find(f"{1:032x}")[1] == pytest.approx([0.2, 0.8])
    assert len(strategy._strength["preflop"]) == 169 and set(strategy._strength["river"]) == {7}
    before = strategy.checksums()
    assert set(before) == {"keys.bin", "menus.bin", "offsets.bin", "probabilities.bin",
                           "states.bin", "meta.json"}
    with (strategy.folder / "meta.json").open("a") as file:
        file.write(" ")
    changed = {name for name, value in strategy.checksums().items() if value != before[name]}
    assert changed == {"meta.json"}


def test_prepare_does_nothing_when_ready(tmp_path, capsys):
    store = baseline.store_dir(tmp_path)
    store.mkdir()
    (store / "meta.json").write_text("{}")
    baseline.prepare(tmp_path, 1)
    assert "ready" in capsys.readouterr().out


def test_the_unlicensed_engine_is_never_loaded(toy):
    import sys

    assert "src.blueprint.abstraction" in sys.modules and "pokers" not in sys.modules

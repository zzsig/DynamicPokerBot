import gzip
import io
import json
import tarfile

import pytest

from conftest import write_model
from pokerbot import baseline

NAMES = ["check", "min"]


def row(key, values, total=1.0):
    return [f"{key:032x}", NAMES, values, total, 1]


def convert(tmp_path, rows, expected=None):
    write_model(tmp_path / "model.gz", rows)
    store = tmp_path / "store"
    store.mkdir()
    parts = [tmp_path / "model.gz"]
    return baseline.convert(parts, store, 1, len(rows) if expected is None else expected), store


def test_rows_survive_conversion(tmp_path):
    from pokerbot.strategy import Rows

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
    from pokerbot.strategy import Rows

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


def test_damaged_download_is_refused(tmp_path):
    name = "flop-k50.bin"
    (tmp_path / name).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="does not match"):
        baseline.fetch_asset(tmp_path, name)


def test_download_is_saved_and_checked(tmp_path, monkeypatch):
    content = b"card table"
    monkeypatch.setitem(baseline.SHA256, "x.bin", baseline.hashlib.sha256(content).hexdigest())
    asked = []

    def fake_open(url):
        asked.append(url)
        return io.BytesIO(content)

    monkeypatch.setattr(baseline.urllib.request, "urlopen", fake_open)
    baseline.fetch_asset(tmp_path, "x.bin")
    baseline.fetch_asset(tmp_path, "x.bin")  # already there, so it is not fetched again
    assert (tmp_path / "x.bin").read_bytes() == content and len(asked) == 1
    assert asked[0].endswith("/releases/download/v0.5.3/x.bin")


def test_source_is_unpacked_once(tmp_path, monkeypatch):
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as archive:
        info = tarfile.TarInfo("project-123/src/hello.py")
        info.size = 2
        archive.addfile(info, io.BytesIO(b"#\n"))
    monkeypatch.setattr(baseline.urllib.request, "urlopen",
                        lambda url: io.BytesIO(packed.getvalue()))
    baseline.fetch_source(tmp_path)
    assert (baseline.source_dir(tmp_path) / "src" / "hello.py").read_text() == "#\n"
    monkeypatch.setattr(baseline.urllib.request, "urlopen", None)
    baseline.fetch_source(tmp_path)


def test_preflop_strengths_are_sensible(monkeypatch):
    monkeypatch.setattr(baseline, "STRENGTH_SAMPLES", 40_000)
    street, table = baseline._strengths((None, "preflop"))
    assert street == "preflop" and len(table) == 169
    assert table["AA"] > table["77"] > table["72o"]
    assert table["AA"] == pytest.approx(0.85, abs=0.08)


def test_prepare_does_nothing_when_ready(tmp_path, capsys):
    store = baseline.store_dir(tmp_path)
    store.mkdir()
    (store / "meta.json").write_text("{}")
    baseline.prepare(tmp_path, 1)
    assert "ready" in capsys.readouterr().out


def test_the_unlicensed_engine_is_never_loaded(toy):
    import sys

    assert "src.blueprint.abstraction" in sys.modules and "pokers" not in sys.modules

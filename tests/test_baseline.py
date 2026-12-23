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
    from pokerbot.cards import hand_value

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
    from pokerbot.strategy import GtoStrategy

    fetched = []
    monkeypatch.setattr(baseline, "fetch_source", lambda data: fetched.append("code"))
    monkeypatch.setattr(baseline, "fetch_asset", lambda folder, name: fetched.append(name))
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

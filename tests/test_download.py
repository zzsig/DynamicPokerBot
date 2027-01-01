"""Fetching the strategy that the bot plays. A small stand-in takes the place of the real one."""

import hashlib
import io
import sys
import tarfile
from urllib.error import URLError

import pytest

from pokerbot.strategies import baseline, download


def pack(names, folder=download.NAME) -> bytes:
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:xz") as archive:
        for name in names:
            info = tarfile.TarInfo(f"{folder}/{name}")
            info.size = len(name)
            archive.addfile(info, io.BytesIO(name.encode()))
    return packed.getvalue()


@pytest.fixture
def site(monkeypatch, tmp_path):
    """Serves `content`, and lists the addresses that were asked for."""
    monkeypatch.setenv("POKERBOT_DATA", str(tmp_path / "data"))

    class Site:
        content, asked = pack(["tree", "habits.json"]), []

    def answer(url, context):
        site.asked.append(url)
        return io.BytesIO(site.content)

    site = Site()
    monkeypatch.setattr(baseline.urllib.request, "urlopen", answer)
    monkeypatch.setattr(download, "SHA256", hashlib.sha256(site.content).hexdigest())
    return site


def test_it_is_downloaded_and_unpacked_once(site, tmp_path):
    assert not download.is_ready()
    download.get()
    assert download.is_ready() and download.folder() == tmp_path / "data" / download.NAME
    assert (download.folder() / "tree").read_text() == "tree"
    assert [path.name for path in (tmp_path / "data").iterdir()] == [download.NAME]
    download.get()
    assert site.asked == ["https://github.com/zzsig/DynamicPokerBot/releases/download/strategy-"
                          f"{download.NAME}/{download.NAME}.tar.xz"]


def test_a_damaged_download_is_refused(site):
    good, site.content = site.content, site.content[:-9]
    with pytest.raises(OSError, match="cut off or damaged"):
        download.get()
    assert not download.is_ready()
    site.content = good
    download.get()
    assert download.is_ready()


def test_stopping_halfway_leaves_nothing_that_looks_ready(site, monkeypatch):
    extract = tarfile.TarFile.extractall

    def stop(archive, path, filter):
        extract(archive, path, filter=filter)
        raise KeyboardInterrupt

    monkeypatch.setattr(tarfile.TarFile, "extractall", stop)
    with pytest.raises(KeyboardInterrupt):
        download.get()
    assert not download.is_ready()
    monkeypatch.setattr(tarfile.TarFile, "extractall", extract)
    download.get()  # goes on with the file that is already there
    assert download.is_ready() and len(site.asked) == 1


def test_a_full_disk_is_noticed_before_the_download(site, monkeypatch):
    monkeypatch.setattr(download.shutil, "disk_usage",
                        lambda path: type("Usage", (), {"free": 1_000_000_000}))
    with pytest.raises(OSError, match="needs 1.4 GB of free disk space"):
        download.get()
    assert not site.asked


def test_the_command(site, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["download"])
    download.main()
    assert f"ready in {download.folder()}" in capsys.readouterr().out


def test_the_command_explains_what_went_wrong(site, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["download"])

    def offline(url, context):
        raise URLError("no internet")

    monkeypatch.setattr(baseline.urllib.request, "urlopen", offline)
    with pytest.raises(SystemExit, match="not ready yet(.|\n)*Run this command again"):
        download.main()

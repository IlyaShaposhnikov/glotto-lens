"""scripts/explore_sources.py: archives go where the build looks for them, written safely."""

import importlib.util
import io
import zipfile
from pathlib import Path
from urllib.error import HTTPError

import pytest

from glotto_lens import sources

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "explore_sources.py"
API = "https://api.github.com/repos"


def load_script():
    """Import the script afresh, so it sees sources.RAW_DIR as the test set it."""
    spec = importlib.util.spec_from_file_location("explore_sources", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def release_archive(name: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(f"{name}/cldf/languages.csv", "ID,Name\nruss1263,Russian\n")
    return buffer.getvalue()


class Response(io.BytesIO):
    """What urlopen returns: a readable body usable as a context manager."""


class BrokenResponse(Response):
    def read(self, *args):
        raise ConnectionResetError("the connection dropped")


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    """The build's raw directory, away from the working directory the old script wrote to."""
    raw = tmp_path / "data-elsewhere" / "raw"
    monkeypatch.setattr(sources, "RAW_DIR", raw)
    monkeypatch.chdir(tmp_path)
    return raw


def test_archives_are_saved_where_the_build_looks_for_them(raw_dir, monkeypatch, capsys):
    script = load_script()
    monkeypatch.setattr(script, "get_json", lambda url: {"tag_name": "v9"})
    requested = []

    def fake_urlopen(request, timeout):
        requested.append(request.full_url)
        return Response(release_archive("repo-9"))

    monkeypatch.setattr(sources, "urlopen", fake_urlopen)
    script.main()

    names = {f"{source.name}-v9.zip" for source in sources.SOURCES}
    assert {path.name for path in raw_dir.iterdir()} == names
    assert not (Path("data") / "raw").exists()
    # the same URL as the build: for the pinned tag the build reuses the very same bytes
    assert requested == [
        f"https://github.com/{s.repo}/archive/refs/tags/v9.zip" for s in sources.SOURCES
    ]
    assert "languages.csv: 1 rows" in capsys.readouterr().out


def test_an_interrupted_download_leaves_no_archive(raw_dir, monkeypatch):
    script = load_script()
    monkeypatch.setattr(script, "get_json", lambda url: {"tag_name": "v9"})
    monkeypatch.setattr(sources, "urlopen", lambda request, timeout: BrokenResponse())
    with pytest.raises(ConnectionResetError):
        script.main()
    assert list(raw_dir.iterdir()) == []  # neither a broken .zip nor a .part


def test_a_repository_without_releases_stops_the_script(monkeypatch):
    script = load_script()
    asked = []

    def no_release(url):
        asked.append(url)
        raise HTTPError(url, 404, "Not Found", None, None)

    monkeypatch.setattr(script, "get_json", no_release)
    with pytest.raises(SystemExit, match="has no releases"):
        script.latest_release("nobody/nothing")
    assert asked == ["https://api.github.com/repos/nobody/nothing/releases/latest"]


def test_the_pinned_release_is_checked_against_its_hash(raw_dir, monkeypatch):
    script = load_script()
    tags = {f"{API}/{s.repo}/releases/latest": s.tag for s in sources.SOURCES}
    monkeypatch.setattr(script, "get_json", lambda url: {"tag_name": tags[url]})
    monkeypatch.setattr(
        sources, "urlopen", lambda request, timeout: Response(release_archive("repo-1"))
    )
    with pytest.raises(sources.ChecksumMismatch, match="grambank v1.0.3"):
        script.main()
    assert list(raw_dir.iterdir()) == []

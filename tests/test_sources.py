import hashlib
import io
import re
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

from glotto_lens import database, sources
from glotto_lens.sources import (
    GRAMBANK,
    ChecksumMismatch,
    CldfArchive,
    MissingDatabase,
    Source,
    cldf_digest,
    cldf_members,
    download,
    read_only,
    read_table,
    read_text,
    read_write,
)


@pytest.fixture
def archive(tmp_path):
    path = tmp_path / "demo-v1.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("demo-1/README.md", "readme")
        zf.writestr("demo-1/cldf/languages.csv", "ID,Name\nruss1263,Russian\nbasq1248,Basque\n")
        zf.writestr("demo-1/cldf/docs/chapter_1.html", "<p>Привет</p>")
    return path


def test_url_points_to_pinned_tag():
    assert GRAMBANK.url == "https://github.com/grambank/grambank/archive/refs/tags/v1.0.3.zip"


def test_cldf_members_keeps_only_cldf_directory(archive):
    assert set(cldf_members(archive)) == {"languages.csv", "docs/chapter_1.html"}


def test_read_table_yields_rows_as_dicts(archive):
    rows = list(read_table(archive, "languages.csv"))
    assert rows == [
        {"ID": "russ1263", "Name": "Russian"},
        {"ID": "basq1248", "Name": "Basque"},
    ]


def test_read_text_decodes_utf8(archive):
    assert read_text(archive, "docs/chapter_1.html") == "<p>Привет</p>"


def test_download_uses_cached_archive(tmp_path):
    source = Source("demo", "nobody/nothing", "v1")
    cached = tmp_path / source.filename
    cached.write_bytes(b"cached")
    assert download(source, tmp_path) == cached


@pytest.mark.parametrize("open_database", [read_only, read_write])
def test_a_missing_database_is_reported_not_created(tmp_path, open_database):
    path = tmp_path / "glottolens.sqlite"
    with pytest.raises(MissingDatabase, match="run 'glotto-lens build' first"):
        open_database(path)
    assert not path.exists()
    assert issubclass(MissingDatabase, sqlite3.OperationalError)  # old handlers still apply


def test_read_only_refuses_writes_and_read_write_allows_them(tmp_path):
    path = tmp_path / "glottolens.sqlite"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE t (x)")
    with closing(read_only(path)) as conn, pytest.raises(sqlite3.OperationalError, match="read"):
        conn.execute("INSERT INTO t VALUES (1)")
    with closing(read_write(path)) as conn, conn:
        conn.execute("INSERT INTO t VALUES (1)")
    with closing(read_only(path)) as conn:
        assert conn.execute("SELECT x FROM t").fetchall() == [(1,)]


def count_opens(monkeypatch) -> list[str]:
    """Record every archive opened through sources from now on."""
    opened = []
    original = zipfile.ZipFile

    def counting(file, *args, **kwargs):
        opened.append(str(file))
        return original(file, *args, **kwargs)

    monkeypatch.setattr(sources.zipfile, "ZipFile", counting)
    return opened


def test_an_open_archive_reads_its_index_once(archive, monkeypatch):
    opened = count_opens(monkeypatch)
    with CldfArchive(archive) as cldf:
        assert set(cldf.members) == {"languages.csv", "docs/chapter_1.html"}
        assert [row["ID"] for row in cldf.table("languages.csv")] == ["russ1263", "basq1248"]
        assert cldf.text("docs/chapter_1.html") == "<p>Привет</p>"
        assert cldf.text("docs/chapter_1.html") == "<p>Привет</p>"
    assert opened == [str(archive)]


class Response(io.BytesIO):
    """What urlopen returns: a readable body usable as a context manager."""


def release(top: str, files: dict[str, str], compression=zipfile.ZIP_STORED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=compression) as zf:
        for name, text in files.items():
            zf.writestr(f"{top}/{name}", text)
    return buffer.getvalue()


FILES = {"cldf/languages.csv": "ID\nruss1263\n", "cldf/docs/a.html": "<p>a</p>", "README": "x"}
TAG_ARCHIVE = release("demo-1", FILES)


def pinned(body: bytes, **changes) -> Source:
    path = Path(tempfile.mkdtemp()) / "pinned.zip"
    path.write_bytes(body)
    return Source("demo", "nobody/nothing", "v1", cldf_digest(path), **changes)


def test_the_pinned_releases_have_their_hashes():
    assert all(re.fullmatch(r"[0-9a-f]{64}", source.cldf_sha256) for source in sources.SOURCES)


def test_the_digest_is_the_one_of_the_comparison_lines(tmp_path):
    path = tmp_path / "a.zip"
    path.write_bytes(TAG_ARCHIVE)
    lines = "".join(
        f"{name}\0{hashlib.sha256(FILES[name].encode()).hexdigest()}\n"
        for name in sorted(n for n in FILES if n.startswith("cldf/"))
    )
    assert cldf_digest(path) == hashlib.sha256(lines.encode()).hexdigest()


def test_the_digest_ignores_packing_and_the_top_folder(tmp_path):
    tag, zipball = tmp_path / "tag.zip", tmp_path / "zipball.zip"
    tag.write_bytes(TAG_ARCHIVE)
    other_readme = {**FILES, "README": "other"}  # outside cldf/: not read by the build
    zipball.write_bytes(release("nobody-nothing-7ae000c", other_readme, zipfile.ZIP_DEFLATED))
    assert tag.read_bytes() != zipball.read_bytes()
    assert cldf_digest(tag) == cldf_digest(zipball)
    changed = tmp_path / "changed.zip"
    changed.write_bytes(release("demo-1", {**FILES, "cldf/languages.csv": "ID\nbasq1248\n"}))
    assert cldf_digest(changed) != cldf_digest(tag)


def test_a_download_with_the_pinned_files_is_kept(tmp_path, monkeypatch):
    zipball = release("nobody-nothing-7ae000c", FILES, zipfile.ZIP_DEFLATED)
    monkeypatch.setattr(sources, "urlopen", lambda request, timeout: Response(zipball))
    path = download(pinned(TAG_ARCHIVE), tmp_path)
    assert path.read_bytes() == zipball
    assert [p.name for p in tmp_path.iterdir()] == ["demo-v1.zip"]


@pytest.mark.parametrize(
    "body",
    [
        release("demo-1", {**FILES, "cldf/languages.csv": "ID\n"}),
        TAG_ARCHIVE[: len(TAG_ARCHIVE) // 2],  # cut off: not a readable zip
    ],
    ids=["other data", "cut off"],
)
def test_a_download_with_other_files_is_deleted(tmp_path, monkeypatch, body):
    monkeypatch.setattr(sources, "urlopen", lambda request, timeout: Response(body))
    with pytest.raises(ChecksumMismatch, match="update the hash in sources.py"):
        download(pinned(TAG_ARCHIVE), tmp_path)
    assert list(tmp_path.iterdir()) == []  # neither the .zip nor the .part


def test_a_cached_archive_with_other_files_stops_and_stays(tmp_path):
    cached = tmp_path / "demo-v1.zip"
    cached.write_bytes(release("demo-1", {"cldf/languages.csv": "ID\n"}))
    with pytest.raises(ChecksumMismatch, match=f"delete {re.escape(str(cached))}"):
        download(pinned(TAG_ARCHIVE), tmp_path)
    assert cached.exists()  # left for the user to look at
    assert download(pinned(cached.read_bytes()), tmp_path) == cached


def test_a_build_from_a_wrong_archive_exits_with_the_message(monkeypatch):
    def mismatch():
        raise ChecksumMismatch("wals v2020.6: the cldf/ files of the archive have SHA-256 0000")

    monkeypatch.setattr(database, "build", mismatch)
    with pytest.raises(SystemExit) as exit_info:
        database.main([])
    assert exit_info.value.code == "wals v2020.6: the cldf/ files of the archive have SHA-256 0000"

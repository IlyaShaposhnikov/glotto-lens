import sqlite3
import zipfile
from contextlib import closing

import pytest

from glotto_lens import sources
from glotto_lens.sources import (
    GRAMBANK,
    CldfArchive,
    MissingDatabase,
    Source,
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

"""Pinned releases of the source datasets: locations, download and table access."""

import csv
import io
import os
import shutil
import sqlite3
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

DATA_DIR = Path(os.environ.get("GLOTTO_LENS_DATA", "data")).expanduser()
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "glottolens.sqlite"
USER_AGENT = "glotto-lens"


class MissingDatabase(sqlite3.OperationalError):
    """No database file: the commands that read it say so instead of creating an empty one.

    A subclass of sqlite3.OperationalError, so code that already handles a database it
    cannot open (hybrid_ready, the report settings) handles this case the same way.
    """


def _open_existing(path: Path | str | None, mode: str) -> sqlite3.Connection:
    """Connect in the given URI mode ("ro" or "rw"), neither of which creates the file.

    The URI is built with as_uri(): a Windows path such as C:\\data\\db.sqlite, a space or
    a "?" in a folder name would break a hand-written "file:{path}" URI.
    """
    path = Path(path or DB_PATH)
    if not path.is_file():
        raise MissingDatabase(f"No database at {path}: run 'glotto-lens build' first")
    return sqlite3.connect(path.resolve().as_uri() + f"?mode={mode}", uri=True)


def read_only(path: Path | str | None = None) -> sqlite3.Connection:
    """Open the database read-only, never creating it."""
    return _open_existing(path, "ro")


def read_write(path: Path | str | None = None) -> sqlite3.Connection:
    """Open the database for writing, never creating it (glotto-lens embed adds vectors)."""
    return _open_existing(path, "rw")


csv.field_size_limit(2**31 - 1)


@dataclass(frozen=True)
class Source:
    name: str
    repo: str
    tag: str

    @property
    def url(self) -> str:
        return f"https://github.com/{self.repo}/archive/refs/tags/{self.tag}.zip"

    @property
    def filename(self) -> str:
        return f"{self.name}-{self.tag}.zip"


GRAMBANK = Source("grambank", "grambank/grambank", "v1.0.3")
WALS = Source("wals", "cldf-datasets/wals", "v2020.6")
GLOTTOLOG = Source("glottolog", "glottolog/glottolog-cldf", "v5.4")
SOURCES = (GRAMBANK, WALS, GLOTTOLOG)


def download(source: Source, raw_dir: Path = RAW_DIR) -> Path:
    """Download the pinned release archive unless it is already cached."""
    target = raw_dir / source.filename
    if target.exists():
        return target
    raw_dir.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    request = Request(source.url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=300) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)
    return target


def _cldf_index(zf: zipfile.ZipFile) -> dict[str, str]:
    members = {}
    for info in zf.infolist():
        parts = info.filename.split("/")
        if not info.is_dir() and len(parts) > 2 and parts[1] == "cldf":
            members["/".join(parts[2:])] = info.filename
    return members


def cldf_members(archive: Path) -> dict[str, str]:
    """Map paths inside the cldf/ directory to their full names in the archive."""
    with zipfile.ZipFile(archive) as zf:
        return _cldf_index(zf)


class CldfArchive:
    """A release archive opened once: its index is read once for any number of files.

    read_table and read_text open the archive for every call, which is fine for a few
    tables; the 151 WALS chapters are read through one CldfArchive instead.

        with CldfArchive(path) as cldf:
            rows = list(cldf.table("chapters.csv"))
            html = cldf.text("docs/chapter_1.html")
    """

    def __init__(self, archive: Path) -> None:
        self._zip = zipfile.ZipFile(archive)
        self.members = _cldf_index(self._zip)

    def __enter__(self) -> "CldfArchive":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def close(self) -> None:
        self._zip.close()

    def table(self, table: str) -> Iterator[dict[str, str]]:
        """Rows of a CLDF table, e.g. "languages.csv", as dictionaries."""
        with self._zip.open(self.members[table]) as raw:
            yield from csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))

    def text(self, path: str) -> str:
        """A text file from the cldf/ directory, e.g. "docs/chapter_1.html"."""
        return self._zip.read(self.members[path]).decode("utf-8")


def read_table(archive: Path, table: str) -> Iterator[dict[str, str]]:
    """Yield rows of a CLDF table, e.g. "languages.csv", as dictionaries."""
    with CldfArchive(archive) as cldf:
        yield from cldf.table(table)


def read_text(archive: Path, path: str) -> str:
    """Return a text file from the cldf/ directory, e.g. "docs/chapter_1.html"."""
    with CldfArchive(archive) as cldf:
        return cldf.text(path)


if __name__ == "__main__":
    for source in SOURCES:
        print(f"{source.name} {source.tag}: {download(source)}")

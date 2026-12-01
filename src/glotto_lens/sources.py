"""Pinned releases of the source datasets: locations, download and table access."""

import csv
import hashlib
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


class ChecksumMismatch(ValueError):
    """A release archive holds other data than the pinned one: the build stops."""


@dataclass(frozen=True)
class Source:
    """A pinned release; cldf_sha256 fingerprints its cldf/ files (None: not checked).

    The fingerprint covers what the build reads, not the zip file: GitHub serves the same
    tag as differently packed archives (archive/refs/tags and the API zipball differ in
    the top folder name and in bytes), and may repack them later.
    """

    name: str
    repo: str
    tag: str
    cldf_sha256: str | None = None

    @property
    def url(self) -> str:
        return f"https://github.com/{self.repo}/archive/refs/tags/{self.tag}.zip"

    @property
    def filename(self) -> str:
        return f"{self.name}-{self.tag}.zip"


GRAMBANK = Source(
    "grambank",
    "grambank/grambank",
    "v1.0.3",
    "6b1925017282780ee2b1e049abb005f817805b150c5eb6e7789bcfa2ee7daa06",
)
WALS = Source(
    "wals",
    "cldf-datasets/wals",
    "v2020.6",
    "d5821d99c1f74638e075b15378da0ac031f7ff1b5c74d35b8b07619271a5cf32",
)
GLOTTOLOG = Source(
    "glottolog",
    "glottolog/glottolog-cldf",
    "v5.4",
    "e4e27a23e3b8b25da15a93d47d46a08dd0a73ea3e68e27f2750d3002fea7b87b",
)
SOURCES = (GRAMBANK, WALS, GLOTTOLOG)


def cldf_digest(archive: Path) -> str:
    """SHA-256 of the cldf/ files of an archive, independent of how the zip is packed.

    One line per file, sorted by path: "cldf/<path>", a NUL, the SHA-256 of the unpacked
    bytes, a newline. The top folder (named differently by every kind of GitHub download)
    and the zip's own bytes, dates and compression do not count.
    """
    digest = hashlib.sha256()
    with zipfile.ZipFile(archive) as zf:
        members = _cldf_index(zf)
        for path in sorted(members):
            content = hashlib.sha256(zf.read(members[path])).hexdigest()
            digest.update(f"cldf/{path}\0{content}\n".encode())
    return digest.hexdigest()


def _check(source: Source, path: Path, cached: bool) -> None:
    """Stop if the archive does not hold the pinned data (a source without a hash passes)."""
    if source.cldf_sha256 is None:
        return
    try:
        actual = cldf_digest(path)
    except zipfile.BadZipFile as error:  # cut off or damaged, including a bad CRC
        actual = f"unreadable ({error})"
    if actual == source.cldf_sha256:
        return
    advice = (
        f"delete {path} and run 'glotto-lens build' again to download it anew"
        if cached
        else "if the release was changed on GitHub, check its contents and update the hash"
        " in sources.py"
    )
    raise ChecksumMismatch(
        f"{source.name} {source.tag}: the cldf/ files of the archive have SHA-256 {actual},"
        f" the pinned release has {source.cldf_sha256}; {advice}"
    )


def download(source: Source, raw_dir: Path = RAW_DIR) -> Path:
    """Download the pinned release archive unless it is already cached.

    The archive, downloaded or cached, must hold the pinned cldf/ files (cldf_digest): a
    wrong or damaged file stops with ChecksumMismatch instead of building a database from
    it. A downloaded file that does not match is deleted; a cached one is left for the
    user to look at.
    """
    target = raw_dir / source.filename
    if target.exists():
        _check(source, target, cached=True)
        return target
    raw_dir.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    request = Request(source.url, headers={"User-Agent": USER_AGENT})
    try:
        with urlopen(request, timeout=300) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        _check(source, partial, cached=False)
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

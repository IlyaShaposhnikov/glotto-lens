"""Download the latest releases of the source datasets and print what is inside.

Exploration helper: run once, read the output, then design the loader. Archives are saved
where the build looks for them (sources.RAW_DIR, under GLOTTO_LENS_DATA if set) and with the
same names and URLs, through sources.download: when the latest release is the pinned one,
the build reuses the archive (checked against the pinned hash of its files), and an interrupted
download leaves no broken file behind. A newer release has no pinned hash to check.
"""

import csv
import io
import json
import sys
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from glotto_lens.sources import RAW_DIR, SOURCES, download

HEADERS = {"Accept": "application/vnd.github+json", "User-Agent": "glotto-lens"}
API = "https://api.github.com/repos"


def get_json(url: str):
    with urlopen(Request(url, headers=HEADERS), timeout=60) as response:
        return json.load(response)


def latest_release(repo: str) -> str:
    """The tag of the latest release.

    There is no fallback to the first tag of /tags: GitHub does not promise to list tags
    newest first, and all three sources publish releases.
    """
    try:
        return get_json(f"{API}/{repo}/releases/latest")["tag_name"]
    except HTTPError as error:
        if error.code == 404:
            sys.exit(f"{repo} has no releases: look for its newest tag by hand")
        raise


def describe(name: str, tag: str, archive: Path) -> None:
    print(f"\n=== {name} {tag} ===")
    with zipfile.ZipFile(archive) as zf:
        files = [info for info in zf.infolist() if not info.is_dir()]

        top_level = Counter(info.filename.split("/")[1] for info in files)
        print("Top-level entries (number of files):")
        for entry, count in sorted(top_level.items()):
            print(f"  {entry}: {count}")

        print("CLDF directory:")
        for info in files:
            parts = info.filename.split("/")[1:]
            if parts[0] != "cldf":
                continue
            path = "/".join(parts[1:])
            if not path.endswith(".csv"):
                print(f"  {path} ({info.file_size / 1024:.0f} KB)")
                continue
            with zf.open(info) as raw:
                reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8", newline=""))
                header = next(reader, [])
                rows = sum(1 for _ in reader)
            print(f"  {path}: {rows} rows | {', '.join(header)}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    csv.field_size_limit(2**31 - 1)
    for source in SOURCES:
        tag = latest_release(source.repo)
        status = "pinned" if tag == source.tag else f"pinned is {source.tag}"
        print(f"{source.name}: latest {tag} ({status})", file=sys.stderr)
        latest = replace(
            source, tag=tag, cldf_sha256=source.cldf_sha256 if tag == source.tag else None
        )
        target = RAW_DIR / latest.filename
        print(f"  {'cached' if target.exists() else 'downloading'}: {target}", file=sys.stderr)
        archive = download(latest, RAW_DIR)
        describe(source.name, tag, archive)


if __name__ == "__main__":
    main()

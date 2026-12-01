import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path

import pytest
from helpers import languoid, make_archive, query, structure

from glotto_lens import database
from glotto_lens.database import build, report
from glotto_lens.search import search


def test_feature_ids_are_prefixed_with_source(db_path):
    ids = {row[0] for row in query(db_path, "SELECT id FROM features")}
    assert ids == {"glottolog:aes", "grambank:GB020", "wals:1A"}


def test_values_are_keyed_by_glottocode(db_path):
    rows = query(
        db_path,
        "SELECT source_language_id, glottocode, code_id FROM feature_values "
        "WHERE source = 'wals' ORDER BY source_language_id",
    )
    assert rows == [
        ("bsq", "basq1248", "wals:1A-2"),
        ("rus", "russ1263", "wals:1A-1"),
        ("xxx", None, "wals:1A-1"),
    ]


def test_unmapped_language_is_kept_for_reporting(db_path):
    rows = query(db_path, "SELECT glottocode FROM source_languages WHERE name = 'Unmapped'")
    assert rows == [(None,)]


def test_empty_coordinates_become_null(db_path):
    rows = query(db_path, "SELECT latitude FROM languoids WHERE glottocode = 'indo1319'")
    assert rows == [(None,)]


def test_report_counts_overlap_and_unknown_values(db_path):
    result = report(db_path)
    assert result["Glottocodes shared by WALS and Grambank"] == [(2,)]
    values = result["Values: total / unknown ('?') / language without glottocode"]
    assert ("grambank", 4, 1, 0) in values
    assert ("wals", 3, 0, 1) in values


def test_dangling_code_reference_is_rejected(tmp_path, archives):
    languages = [{"ID": "rus", "Name": "Russian", "Glottocode": "russ1263"}]
    wals = structure(languages, "1A", [("rus", "1")])
    wals["values.csv"][0]["Code_ID"] = "missing"
    archives["wals"] = make_archive(tmp_path / "broken.zip", wals)
    with pytest.raises(sqlite3.IntegrityError):
        build(tmp_path / "broken.sqlite", archives)
    assert not (tmp_path / "broken.sqlite").exists()
    assert not (tmp_path / "broken.part").exists()  # the partial build is deleted too


def test_a_failed_build_keeps_the_old_database_and_deletes_the_partial_file(
    tmp_path, archives, monkeypatch
):
    path = build(tmp_path / "glottolens.sqlite", archives)
    before = path.read_bytes()

    def interrupted(conn):
        raise KeyboardInterrupt  # Ctrl+C in the middle of the build

    monkeypatch.setattr(database, "load_documents", interrupted)
    with pytest.raises(KeyboardInterrupt):
        build(path, archives)
    assert path.read_bytes() == before
    assert not path.with_suffix(".part").exists()


def test_a_database_open_elsewhere_gets_a_clear_message(tmp_path, archives, monkeypatch, capsys):
    path = tmp_path / "glottolens.sqlite"
    replace = Path.replace

    def locked(self, target):
        if Path(target) == path:  # what Windows does while the demo has the file open
            raise PermissionError(13, "The process cannot access the file")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(database, "DB_PATH", path)
    monkeypatch.setattr(database, "build", lambda: build(path, archives))
    with pytest.raises(SystemExit) as exit_info:
        database.main([])
    assert "close the programs that have it open" in str(exit_info.value.code)
    assert not path.exists() and not path.with_suffix(".part").exists()


def test_report_never_creates_a_database(tmp_path):
    path = tmp_path / "missing.sqlite"
    with pytest.raises(sqlite3.OperationalError, match="glotto-lens build"):
        report(path)
    assert not path.exists()


def test_chapter_without_html_is_skipped(db_path):
    assert query(db_path, "SELECT id, url FROM chapters") == [("1", "https://wals.info/chapter/1")]


def test_blocks_keep_the_source_text_unchanged(db_path):
    rows = query(db_path, "SELECT kind, section, text, feature_id FROM blocks ORDER BY position")
    assert rows == [
        ("paragraph", "1. Intro", "Russian text.", None),
        ("values", "1. Intro", "Values of Map 1A.", "wals:1A"),
    ]


def test_block_languages_are_mapped_to_glottocodes(db_path):
    rows = query(
        db_path,
        "SELECT b.kind, l.glottocode FROM block_languages l JOIN blocks b ON b.id = l.block_id",
    )
    assert rows == [("paragraph", "russ1263")]


def test_two_wals_codes_of_one_language_link_a_block_once(tmp_path, archives):
    languages = [
        {"ID": "rus", "Name": "Russian", "Glottocode": "russ1263"},
        {"ID": "ruo", "Name": "Russian (Old)", "Glottocode": "russ1263"},
    ]
    wals = structure(languages, "1A", [("rus", "1"), ("ruo", "1")])
    wals["parameters.csv"][0]["Chapter_ID"] = "1"
    wals["chapters.csv"] = [{"ID": "1", "Name": "Chapter", "Contributor": "", "Citation": ""}]
    chapter = (
        '<div id="description"><p><a class="Language" href="x/wals_code_rus">Russian</a> and '
        '<a class="Language" href="x/wals_code_ruo">Old Russian</a>.</p></div>'
    )
    archives["wals"] = make_archive(tmp_path / "two.zip", wals, {"docs/chapter_1.html": chapter})
    path = build(tmp_path / "two.sqlite", archives)
    assert query(path, "SELECT glottocode FROM block_languages") == [("russ1263",)]
    assert query(path, "SELECT glottocode FROM document_languages") == [("russ1263",)]


def test_isolates_are_stored_as_numbers(db_path):
    rows = query(
        db_path,
        "SELECT glottocode, is_isolate, typeof(is_isolate) FROM languoids "
        "WHERE glottocode IN ('russ1263', 'basq1248', 'indo1319') ORDER BY glottocode",
    )
    assert rows == [
        ("basq1248", 1, "integer"),
        ("indo1319", None, "null"),
        ("russ1263", 0, "integer"),
    ]
    assert report(db_path)["Languoids marked as isolates, by level"] == [("language", 1)]


def test_an_isolate_flag_that_is_not_a_boolean_stops_the_build(tmp_path, archives):
    glottolog = structure([languoid("xxxx1234", "X", "language")], "aes", [("xxxx1234", "1")])
    glottolog["languages.csv"][0]["Is_Isolate"] = "maybe"
    glottolog["names.csv"] = [
        {"ID": "1", "Language_ID": "xxxx1234", "Name": "X", "Provider": "", "lang": ""}
    ]
    archives["glottolog"] = make_archive(tmp_path / "flag.zip", glottolog)
    with pytest.raises(ValueError, match="Is_Isolate of xxxx1234: 'maybe' is not a boolean"):
        build(tmp_path / "flag.sqlite", archives)


def test_the_report_shows_the_section_of_every_feature_card(db_path):
    assert report(db_path)["Feature cards by source and section"] == [
        ("grambank", "Summary", 1),
        ("wals", "Overview", 1),
    ]


def test_chapter_documents_leave_value_tables_to_feature_cards(db_path):
    rows = query(db_path, "SELECT section, text FROM documents WHERE kind = 'chapter'")
    assert rows == [("1. Intro", "Russian text.")]


def test_wals_feature_card_names_chapter_and_distribution(db_path):
    rows = query(db_path, "SELECT section, text, url FROM documents WHERE feature_id = 'wals:1A'")
    card = (
        "WALS feature 1A: Feature\n"
        'Described in the WALS chapter "Chapter" by A. Author.\n\n'
        "Distribution in WALS v2020.6 data:\n"
        "- yes: 2 languages\n"
        "- no: 1 language\n"
        "Total: 3 languages"
    )
    assert rows == [
        ("Overview", card, "https://wals.info/feature/1A"),  # no summary in the description
        ("Description", "Text", "https://wals.info/feature/1A"),
    ]


def test_grambank_feature_documents_follow_description_sections(db_path):
    rows = query(
        db_path,
        "SELECT section, text FROM documents WHERE feature_id = 'grambank:GB020' ORDER BY position",
    )
    card = (
        "Grambank feature GB020: Feature\n\n"
        "Short summary.\n\n"
        "Distribution in Grambank v1.0.3 data:\n"
        "- yes: 3 languages\n"
        "- no: 0 languages\n"
        "- not known (?): 1 language\n"
        "Total: 4 languages"
    )
    assert rows == [("Summary", card), ("Procedure", "Code 1 if present.")]


def test_only_wals_and_grambank_features_get_cards(db_path):
    rows = query(db_path, "SELECT DISTINCT feature_id FROM documents WHERE kind = 'feature'")
    assert {row[0] for row in rows} == {"wals:1A", "grambank:GB020"}


def test_built_database_has_no_foreign_key_violations(db_path):
    assert report(db_path)["Foreign key violations"] == []


def test_search_works_on_the_built_database(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        hits = search(conn, "present")
    procedure = [hit for hit in hits if hit.section == "Procedure"]
    assert [hit.urls for hit in procedure] == [("https://grambank.clld.org/parameters/GB020",)]


def test_chapters_are_read_from_one_open_archive(tmp_path, archives, monkeypatch):
    # every chapter used to open the archive and read its index again (151 in WALS)
    from glotto_lens import sources

    def wals_opens(chapters: int, name: str) -> int:
        with zipfile.ZipFile(archives["wals"]) as zf:
            files = {info.filename: zf.read(info) for info in zf.infolist()}
        chapter = files["repo-1/cldf/docs/chapter_1.html"]
        rows = "ID,Name,Contributor,Citation\r\n" + "".join(
            f"{n},Chapter {n},A. Author,Cite\r\n" for n in range(1, chapters + 1)
        )
        path = tmp_path / f"{name}.zip"
        with zipfile.ZipFile(path, "w") as zf:
            for member, data in files.items():
                zf.writestr(member, rows if member.endswith("chapters.csv") else data)
            for n in range(2, chapters + 1):
                zf.writestr(f"repo-1/cldf/docs/chapter_{n}.html", chapter)
        opened = []
        original = zipfile.ZipFile

        def counting(file, *args, **kwargs):
            opened.append(str(file))
            return original(file, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(sources.zipfile, "ZipFile", counting)
            build(tmp_path / f"{name}.sqlite", {**archives, "wals": path})
        assert query(tmp_path / f"{name}.sqlite", "SELECT COUNT(*) FROM chapters") == [(chapters,)]
        return opened.count(str(path))

    assert wals_opens(1, "one") == wals_opens(5, "five")

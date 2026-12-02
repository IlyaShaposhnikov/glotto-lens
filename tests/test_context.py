import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from glotto_lens import context as context_module
from glotto_lens.context import (
    Context,
    build_context,
    language_block,
    main,
    related_features,
    render_context,
    text_citations,
)
from glotto_lens.search import Hit, search


@pytest.fixture
def conn(db_path):
    with closing(sqlite3.connect(db_path)) as connection:
        yield connection


def values(context):
    return {
        evidence.feature_id: [(fact.value, fact.from_dialect) for fact in evidence.facts]
        for evidence in context.evidence
    }


def add_chapter_text(conn, text, glottocode):
    conn.execute("INSERT INTO chapters VALUES ('2', 'Other', NULL, NULL, 'https://x/2')")
    cursor = conn.execute(
        "INSERT INTO documents (kind, title, section, text, position) "
        "VALUES ('chapter', 'Other', '1. Other', ?, 0)",
        (text,),
    )
    conn.execute("INSERT INTO document_chapters VALUES (?, '2')", (cursor.lastrowid,))
    conn.execute("INSERT INTO document_languages VALUES (?, ?)", (cursor.lastrowid, glottocode))
    conn.execute("INSERT INTO documents_fts (documents_fts) VALUES ('rebuild')")


def test_feature_documents_bring_the_language_values(conn):
    context = build_context(conn, "feature distribution", "Russian")
    assert context.languoid.glottocode == "russ1263"
    assert values(context) == {"grambank:GB020": [("yes", False)], "wals:1A": [("yes", False)]}


def test_without_feature_documents_the_best_chapter_decides(conn):
    hits = build_context(conn, "Russian").hits
    assert [hit.kind for hit in hits] == ["chapter"]
    assert related_features(conn, hits) == ["wals:1A"]


def test_language_texts_on_unrelated_chapters_are_dropped(conn, monkeypatch):
    add_chapter_text(conn, "Russian feature distribution aside.", "russ1263")
    assert "Other" in [hit.title for hit in build_context(conn, "feature distribution").hits]
    monkeypatch.setattr(context_module, "TEXT_LIMIT", 0)
    hits = build_context(conn, "feature distribution", "Russian").hits
    assert "Other" not in [hit.title for hit in hits]


def test_language_texts_on_related_chapters_are_kept(conn, monkeypatch):
    monkeypatch.setattr(context_module, "TEXT_LIMIT", 0)
    monkeypatch.setattr(context_module, "FEATURE_TEXT_LIMIT", 1)
    hits = build_context(conn, "text", "Russian").hits
    assert [hit.kind for hit in hits] == ["feature", "chapter"]


def test_features_come_from_the_pool_but_only_top_documents_are_texts(conn, monkeypatch):
    monkeypatch.setattr(context_module, "TEXT_LIMIT", 0)
    monkeypatch.setattr(context_module, "FEATURE_TEXT_LIMIT", 0)
    context = build_context(conn, "feature distribution", "Russian")
    assert set(values(context)) == {"grambank:GB020", "wals:1A"}
    assert [hit for hit in context.hits if hit.kind == "feature"] == []


def test_a_narrow_pool_limits_the_features(conn, monkeypatch):
    monkeypatch.setattr(context_module, "TEXT_LIMIT", 0)
    monkeypatch.setattr(context_module, "MAX_FEATURES", 1)
    monkeypatch.setattr(context_module, "FEATURE_TEXT_LIMIT", 0)
    assert len(build_context(conn, "feature distribution", "Russian").evidence) == 1


def test_texts_are_only_about_features_with_values(conn, monkeypatch):
    monkeypatch.setattr(context_module, "TEXT_LIMIT", 0)
    monkeypatch.setattr(context_module, "MAX_FEATURES", 1)
    monkeypatch.setattr(context_module, "FEATURE_TEXT_LIMIT", 6)
    context = build_context(conn, "feature distribution", "Russian")
    shown = {e.feature_id for e in context.evidence}
    assert {hit.feature_id for hit in context.hits if hit.kind == "feature"} == shown


def test_missing_and_borrowed_values_are_explicit(conn):
    context = build_context(conn, "feature distribution", "Tula")
    assert values(context) == {"grambank:GB020": [("yes", True)], "wals:1A": []}
    rendered = render_context(context)
    assert "WALS 1A Feature: no value recorded https://wals.info/feature/1A" in rendered
    assert "recorded for dialect tuln1234" in rendered


def test_rendered_context_labels_links_and_attributes_evidence(conn):
    rendered = render_context(build_context(conn, "Russian feature distribution", "Russian"))
    assert "Language: Russian (glottocode russ1263;" in rendered
    assert "https://wals.info/datapoint/1A/wals_code_rus" in rendered
    assert "https://grambank.clld.org/valuesets/GB020-russ1263" in rendered
    assert "Glottolog endangerment status: yes (EGIDS: 6b)" in rendered
    assert "1. Intro (by A. Author) https://wals.info/chapter/1" in rendered
    assert "[V1] " in rendered and "[T1] " in rendered


def test_passages_are_ordered_by_score_and_not_repeated(conn):
    hits = build_context(conn, "feature distribution", "Russian").hits
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert len({(hit.title, hit.section, hit.text) for hit in hits}) == len(hits)


def test_unknown_language_is_reported_and_texts_still_found(conn):
    context = build_context(conn, "feature", "Klingon")
    assert context.languoid is None and context.hits
    assert "'Klingon' was not found in Glottolog" in render_context(context)


def test_other_candidates_are_listed(conn):
    rendered = render_context(build_context(conn, "feature", "Basque"))
    assert "Other languages matching 'Basque': Basque (basq9999)" in rendered


def test_question_without_searchable_words_is_rendered_completely(conn):
    rendered = render_context(build_context(conn, "what is the?", "Russian"))
    assert "No feature matched the question." in rendered
    assert "No text matched the question." in rendered


def test_command_line_prints_the_context(db_path, monkeypatch, capsys):
    monkeypatch.setattr(context_module, "DB_PATH", db_path)
    main(["feature distribution", "-l", "Russian"])
    assert "Values recorded for Russian:" in capsys.readouterr().out


def test_sources_match_the_labels_of_the_rendered_context(conn):
    context = build_context(conn, "feature distribution", "Tula")
    rendered = render_context(context)
    labels = context_module.citations(context)
    assert labels and all(f"[{label}] " in rendered for label in labels)
    assert labels["V1"].url in rendered


def test_the_language_block_is_the_context_without_the_value_lines(conn, monkeypatch):
    monkeypatch.setattr(context_module, "MAX_FEATURES", 1)
    context = build_context(conn, "feature distribution", "Russian")
    block = language_block(context)
    assert block.startswith("Language: Russian (glottocode russ1263;")
    assert "Glottolog endangerment status: yes (EGIDS: 6b)" in block
    assert "more related features not shown" in block
    assert "[V1]" not in block and "[V1]" in render_context(context)
    rendered = render_context(context)
    assert all(line in rendered for line in block.splitlines())


def test_the_language_block_says_what_was_not_found(conn):
    assert language_block(build_context(conn, "feature", "Klingon")) == (
        "Language: 'Klingon' was not found in Glottolog."
    )
    assert "No feature matched the question." in language_block(build_context(conn, "zzz", "rus"))
    assert language_block(build_context(conn, "feature")) is None


def add_chapter_texts(conn, chapter, texts, glottocode):
    conn.execute("INSERT INTO chapters VALUES (?, 'Other', NULL, NULL, 'https://x/2')", (chapter,))
    for text in texts:
        cursor = conn.execute(
            "INSERT INTO documents (kind, title, section, text, position) "
            "VALUES ('chapter', 'Other', '1. Other', ?, 0)",
            (text,),
        )
        conn.execute("INSERT INTO document_chapters VALUES (?, ?)", (cursor.lastrowid, chapter))
        conn.execute("INSERT INTO document_languages VALUES (?, ?)", (cursor.lastrowid, glottocode))
    conn.execute("INSERT INTO documents_fts (documents_fts) VALUES ('rebuild')")


def test_mentions_on_unrelated_chapters_do_not_take_the_places(conn, monkeypatch):
    texts = [f"Text, text and text {number}." for number in range(3)]
    add_chapter_texts(conn, "2", texts, "russ1263")
    unrelated = search(conn, "text", context_module.LANGUAGE_TEXT_LIMIT, "russ1263")
    assert {hit.text for hit in unrelated} == set(texts)  # they win the language search
    monkeypatch.setattr(context_module, "TEXT_LIMIT", 0)
    monkeypatch.setattr(context_module, "FEATURE_TEXT_LIMIT", 0)
    context = build_context(conn, "text", "Russian")
    assert "wals:1A" in values(context)
    assert [(hit.title, hit.text) for hit in context.hits] == [("Chapter", "Russian text.")]


def test_hybrid_texts_start_with_the_features_in_the_order_of_the_pool(conn, monkeypatch):
    from glotto_lens import vectors

    def pool(conn, question, limit, embedder):
        hits = search(conn, question, limit, per_feature=True)
        # fused scores are ranks, below the BM25 scores of chapter texts
        return [replace(hit, score=1e-12 / rank) for rank, hit in enumerate(hits, start=1)]

    monkeypatch.setattr(vectors, "hybrid_features", pool)
    question = "feature distribution text"
    expected = [hit.document_id for hit in pool(conn, question, 8, None)][:3]
    context = build_context(conn, question, "Russian", embedder=object())
    kinds = [hit.kind for hit in context.hits]
    assert context.search == "hybrid" and "chapter" in kinds
    assert kinds == ["feature"] * len(expected) + ["chapter"] * (len(kinds) - len(expected))
    assert [hit.document_id for hit in context.hits[: len(expected)]] == expected
    # BM25 alone still orders all texts by score
    scores = [hit.score for hit in build_context(conn, question, "Russian", embedder=None).hits]
    assert scores == sorted(scores, reverse=True)


def test_a_top_level_family_and_a_missing_area_are_named_as_such(conn):
    conn.execute("UPDATE languoids SET macroarea = NULL WHERE glottocode = 'indo1319'")
    family = language_block(build_context(conn, "feature", "Indo-European")).splitlines()[0]
    assert "family none (a top-level family itself)" in family
    assert "area" not in family and "None" not in family
    basque = language_block(build_context(conn, "feature", "Basque")).splitlines()[0]
    assert "family none (isolate or unclassified); area Eurasia;" in basque


def test_a_text_without_a_section_is_named_by_its_chapter():
    hits = [
        Hit(1, 2.0, "chapter", "Order of Negative Morpheme and Verb", "", "Intro.", ("u1",), ""),
        Hit(2, 1.0, "chapter", "Tone", "1. Introduction", "Tones.", ("u2",), ""),
    ]
    found = text_citations(Context("negation", hits=hits))
    assert [citation.title for citation in found] == [
        "Order of Negative Morpheme and Verb",
        "Tone / 1. Introduction",
    ]

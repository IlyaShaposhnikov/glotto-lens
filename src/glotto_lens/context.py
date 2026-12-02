"""Assemble the evidence for one question: matching texts and the language's recorded values.

This is the retrieval half of question answering. The rendered context lists every piece of
evidence with a label ([V1], [T1]) and a link, so an answer can cite what it relies on.

Which features to report values for:
- feature documents (cards and their sections) name their feature exactly, so they decide.
  Features are chosen from a pool of the best-matching features, each with its best
  document only (MAX_FEATURES of them, or more when more texts are shown): a Grambank
  feature has several section documents, which would otherwise fill the pool with one
  feature. The best documents of the first
  FEATURE_TEXT_LIMIT features are shown as texts; the other features add value lines (one
  short line per feature), not long passages;
- only when no feature document matches, the chapter of the best chapter text decides.
Chapter texts that mention the language are searched only among the chapters of those
features (before the limit, so mentions on unrelated topics never take the places).

Texts are ordered by BM25 score. With hybrid search, feature scores are ranks (1, 1/2, ...)
and cannot be sorted together with BM25 scores, so the feature documents come first in the
order of the pool, then the chapter texts by BM25 score.
"""

import argparse
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass, field

from glotto_lens.documents import DISPLAY_NAMES, FEATURE_URLS
from glotto_lens.languages import (
    UNKNOWN_LABEL,
    Fact,
    Languoid,
    find_languages,
    language_profile,
)
from glotto_lens.search import Hit, search
from glotto_lens.sources import DB_PATH, MissingDatabase, read_only

TEXT_LIMIT = 5
FEATURE_TEXT_LIMIT = 3  # of their documents, shown as texts
LANGUAGE_TEXT_LIMIT = 3
MAX_FEATURES = 8
# An embedder (glotto_lens.vectors) turns on hybrid search for the feature pool: BM25 and
# embeddings fused as vectors.FUSION says. None: BM25 only.
EMBEDDER = None
SETTING = object()  # build_context(embedder=SETTING): use the module's EMBEDDER (the CLI)
VALUE_URLS = {
    "wals": "https://wals.info/datapoint/{feature}/wals_code_{entry}",
    "grambank": "https://grambank.clld.org/valuesets/{feature}-{entry}",
}
STATUS_NAMES = {"aes": "endangerment status", "med": "most extensive description"}

CHAPTER_FEATURES = """
    SELECT f.id FROM document_chapters dc
    JOIN features f ON f.chapter_id = dc.chapter_id AND f.source = 'wals'
    WHERE dc.document_id = ? ORDER BY dc.chapter_id, f.rowid"""

AUTHORS = """
    SELECT c.contributors FROM document_chapters dc JOIN chapters c ON c.id = dc.chapter_id
    WHERE dc.document_id = ? AND c.contributors IS NOT NULL ORDER BY c.rowid LIMIT 1"""

FEATURE = "SELECT source, local_id, name, chapter_id FROM features WHERE id = ?"


@dataclass(frozen=True)
class FeatureEvidence:
    """A feature the texts point to, with the language's values for it (may be empty)."""

    feature_id: str
    source: str
    local_id: str
    name: str
    url: str
    facts: tuple[Fact, ...] = ()


@dataclass(frozen=True)
class Citation:
    """A labelled piece of evidence as shown to the model: [V1], [T1], ..."""

    label: str
    title: str
    url: str
    feature_id: str | None = None  # for [V…]: the feature the value belongs to
    value: str | None = None  # for [V…]: the recorded value, None when there is none
    known: bool = False  # for [V…]: the value is coded (not '?' and not free text)


@dataclass
class Context:
    question: str
    language_query: str | None = None
    languoid: Languoid | None = None
    other_candidates: list[Languoid] = field(default_factory=list)
    status: dict[str, str | None] = field(default_factory=dict)
    hits: list[Hit] = field(default_factory=list)
    authors: dict[int, str] = field(default_factory=dict)
    evidence: list[FeatureEvidence] = field(default_factory=list)
    dropped_features: int = 0
    search: str = "bm25"  # how the feature pool was ranked: "bm25" or "hybrid"


def _join(*groups: list[Hit]) -> list[Hit]:
    """Join hit lists in their order, dropping repeated documents and passages."""
    joined, seen = [], set()
    for hit in (hit for group in groups for hit in group):
        key = (hit.title, hit.section, hit.text)
        if hit.document_id in seen or key in seen:
            continue
        seen.update({hit.document_id, key})
        joined.append(hit)
    return joined


def _merge(*groups: list[Hit]) -> list[Hit]:
    """Join hit lists, drop repeated passages and order everything by score."""
    return sorted(_join(*groups), key=lambda hit: (-hit.score, hit.document_id))


def related_features(conn: sqlite3.Connection, hits: list[Hit]) -> list[str]:
    """Features the hits are about: feature documents first, else the best chapter's maps."""
    features = [hit.feature_id for hit in hits if hit.feature_id]
    if not features:
        chapters = [hit for hit in hits if hit.kind == "chapter"]
        if chapters:
            rows = conn.execute(CHAPTER_FEATURES, (chapters[0].document_id,))
            features = [row[0] for row in rows]
    return list(dict.fromkeys(features))


def pool_size() -> int:
    """How many features are searched. The pool has one document per feature, so features
    beyond MAX_FEATURES would be dropped anyway; it still covers the shown texts."""
    return max(MAX_FEATURES, FEATURE_TEXT_LIMIT)


def build_context(
    conn: sqlite3.Connection,
    question: str,
    language: str | None = None,
    embedder=SETTING,
) -> Context:
    """Collect texts for the question and, if a language is given, its values.

    embedder: an embedder for hybrid search, None for BM25 only, or by default the module
    setting EMBEDDER. Library callers pass it, so concurrent calls never share state.
    """
    if embedder is SETTING:
        embedder = EMBEDDER
    context = Context(question, language)
    candidates = find_languages(conn, language) if language else []
    if candidates:
        context.languoid, *context.other_candidates = candidates
    glottocode = context.languoid.glottocode if context.languoid else None

    if embedder is not None:
        from glotto_lens.vectors import hybrid_features  # numpy only when it is used

        context.search = "hybrid"
        # Fused scores (1, 1/2, 1/3, ... for reserved slots; about 1/60 for RRF) cannot be
        # sorted together with BM25 scores (units to tens), so the pool alone ranks the
        # features, and the general search adds only chapter texts: its BM25-ranked feature
        # documents would bring back the order the hybrid pool is there to correct.
        general = search(conn, question, TEXT_LIMIT, kind="chapter")
        pool = hybrid_features(conn, question, pool_size(), embedder)
        features = related_features(conn, [*pool, *general])
    else:
        general = search(conn, question, TEXT_LIMIT)
        pool = search(conn, question, pool_size(), per_feature=True)
        features = related_features(conn, _merge(general, pool))
    # texts only for features whose values are shown
    feature_texts = pool[: min(FEATURE_TEXT_LIMIT, MAX_FEATURES)]
    context.dropped_features = max(0, len(features) - MAX_FEATURES)
    features = features[:MAX_FEATURES]

    rows = [conn.execute(FEATURE, (feature_id,)).fetchone() for feature_id in features]
    chapters = {row[3] for row in rows if row[0] == "wals" and row[3]}
    mentioning = (
        search(conn, question, LANGUAGE_TEXT_LIMIT, glottocode, chapters=chapters)
        if glottocode and chapters
        else []
    )
    if embedder is not None:
        # hybrid feature scores are ranks: the pool's order first, then BM25 for chapters
        context.hits = _join(feature_texts, _merge(general, mentioning))
    else:
        context.hits = _merge(_merge(general, feature_texts), mentioning)
    for hit in context.hits:
        author = conn.execute(AUTHORS, (hit.document_id,)).fetchone()
        if author and hit.kind == "chapter":
            context.authors[hit.document_id] = author[0]

    profile = language_profile(conn, glottocode) if glottocode else None
    if profile:
        context.status = profile.status
    for feature_id, (source, local_id, name, _) in zip(features, rows, strict=True):
        facts = tuple(
            fact
            for fact in (profile.facts if profile else [])
            if f"{fact.source}:{fact.feature}" == feature_id
        )
        url = FEATURE_URLS[source].format(local_id)
        context.evidence.append(FeatureEvidence(feature_id, source, local_id, name, url, facts))
    return context


def _value_text(fact: Fact) -> str:
    value = UNKNOWN_LABEL if fact.value is None else fact.value
    notes = [f"entry: {fact.entry}"]
    if fact.from_dialect:
        notes.append(f"recorded for dialect {fact.glottocode}")
    elif not fact.main:
        notes.append("secondary entry")
    return f"{value} ({'; '.join(notes)})"


def value_citations(context: Context) -> list[Citation]:
    """The [V…] lines of the context, in the order they are rendered."""
    if context.languoid is None:
        return []
    found: list[Citation] = []
    for evidence in context.evidence:
        title = f"{DISPLAY_NAMES[evidence.source]} {evidence.local_id} {evidence.name}"
        if not evidence.facts:
            label = f"V{len(found) + 1}"
            text = f"{title}: no value recorded"
            found.append(Citation(label, text, evidence.url, evidence.feature_id))
        for fact in evidence.facts:
            url = VALUE_URLS[fact.source].format(feature=fact.feature, entry=fact.entry_id)
            text = f"{title}: {_value_text(fact)}"
            label = f"V{len(found) + 1}"
            found.append(Citation(label, text, url, evidence.feature_id, fact.value, fact.known))
    return found


def text_citations(context: Context) -> list[Citation]:
    """The [T…] passages of the context, in the order they are rendered."""
    found = []
    for number, hit in enumerate(context.hits, start=1):
        author = context.authors.get(hit.document_id)
        by = f" (by {author})" if author else ""
        title = f"{hit.title} / {hit.section}" if hit.section else hit.title  # an introduction
        found.append(Citation(f"T{number}", f"{title}{by}", " ".join(hit.urls)))
    return found


def citations(context: Context) -> dict[str, Citation]:
    """All labelled evidence of the context by label."""
    found = value_citations(context) + text_citations(context)
    return {citation.label: citation for citation in found}


def glottolog_url(glottocode: str) -> str:
    return f"https://glottolog.org/resource/languoid/id/{glottocode}"


def _language_head(context: Context) -> list[str]:
    """The language, its other candidates and status; or that the language was not found."""
    languoid = context.languoid
    if languoid is None:
        if context.language_query:
            return [f"Language: {context.language_query!r} was not found in Glottolog."]
        return []
    if languoid.family:
        family = languoid.family
    elif languoid.level == "family":  # a top-level family belongs to no other family
        family = "none (a top-level family itself)"
    else:
        family = "none (isolate or unclassified)"
    details = [f"glottocode {languoid.glottocode}", f"family {family}"]
    if languoid.macroarea:
        details.append(f"area {languoid.macroarea}")
    details.append(glottolog_url(languoid.glottocode))
    lines = [f"Language: {languoid.name} ({'; '.join(details)})"]
    if context.other_candidates:
        others = ", ".join(f"{c.name} ({c.glottocode})" for c in context.other_candidates)
        lines.append(f"Other languages matching {context.language_query!r}: {others}")
    for key, value in context.status.items():
        lines.append(f"Glottolog {STATUS_NAMES.get(key, key)}: {value}")
    return lines


def _language_notes(context: Context) -> list[str]:
    """What the value lines do not say: no matching feature, or features left out."""
    if context.languoid is None:
        return []
    lines = []
    if not context.evidence:
        lines.append("No feature matched the question.")
    if context.dropped_features:
        lines.append(f"({context.dropped_features} more related features not shown.)")
    return lines


def language_block(context: Context) -> str | None:
    """The language part of the context without its [V…] lines, or None when the question
    named no language: for callers that show the value lines separately (LangChain)."""
    lines = [*_language_head(context), *_language_notes(context)]
    return "\n".join(lines) if lines else None


def _language_lines(context: Context) -> list[str]:
    head = _language_head(context)
    if context.languoid is None:
        return [*head, ""] if head else []
    lines = [*head, "", f"Values recorded for {context.languoid.name}:"]
    for source in value_citations(context):
        lines.append(f"[{source.label}] {source.title} {source.url}")
    return [*lines, *_language_notes(context), ""]


def render_context(context: Context) -> str:
    """Render the context as plain text with labelled, linked evidence."""
    lines = [f"Question: {context.question}", "", *_language_lines(context), "Texts:"]
    if not context.hits:
        lines.append("No text matched the question.")
    for source, hit in zip(text_citations(context), context.hits, strict=True):
        lines.append(f"[{source.label}] {source.title} {source.url}")
        lines += [hit.text, ""]
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Show the evidence collected for a question.")
    parser.add_argument("question", help="question in English, e.g. 'word order'")
    parser.add_argument("-l", "--language", help="language name or code, e.g. Russian or rus")
    parser.add_argument(
        "--hybrid", action="store_true", help="BM25 and embeddings (needs 'glotto-lens embed')"
    )
    args = parser.parse_args(argv)
    global EMBEDDER
    try:
        if args.hybrid:
            from glotto_lens.vectors import default_embedder

            EMBEDDER = default_embedder()
        with closing(read_only(DB_PATH)) as conn:
            print(render_context(build_context(conn, args.question, args.language)))
    except (RuntimeError, MissingDatabase) as error:
        # no vectors, no API key (ModelError is a RuntimeError too) or no database
        sys.exit(str(error))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

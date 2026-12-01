"""Find languages by name or code and collect what the databases say about them."""

import argparse
import sqlite3
import sys
import unicodedata
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field, replace

from glotto_lens.sources import DB_PATH, MissingDatabase, read_only

PROFILE_SOURCES = ("wals", "grambank")
STATUS_FEATURES = ("aes", "med")
UNKNOWN_LABEL = "not known (?)"
# Words that name the category rather than the language: "Russian language" -> "russian",
# "на русском языке" -> "на русском"; every case form of the Russian word.
FILLER_WORDS = frozenset(
    {"language", "languages", "lang"}
    | {"язык", "языка", "языку", "языком", "языке"}
    | {"языки", "языков", "языкам", "языками", "языках"}
)
# Modifier letters that stand for an apostrophe or a glottal stop: "Kʼicheʼ" (U+02BC),
# Hawaiian ʻokina, saltillo. str.isalnum() counts them as letters, so without this list
# "Kʼicheʼ" would not find "K'iche'", whose ASCII apostrophe is punctuation.
APOSTROPHES = frozenset("ʹʺʻʼʽʾʿˈˊˋꞋꞌ")

NAME_SOURCES = """
    SELECT glottocode, name, 'glottolog' FROM languoids
    UNION ALL
    SELECT n.glottocode, n.name, 'alternative' FROM names n JOIN languoids l USING (glottocode)
    UNION ALL
    SELECT s.glottocode, s.name, s.source
    FROM source_languages s JOIN languoids l USING (glottocode)
    WHERE s.source IN ('wals', 'grambank')
    UNION ALL
    SELECT s.glottocode, s.source_language_id, 'wals_code'
    FROM source_languages s JOIN languoids l USING (glottocode)
    WHERE s.source = 'wals'
    UNION ALL
    SELECT glottocode, iso639_3, 'iso' FROM languoids WHERE iso639_3 IS NOT NULL
    UNION ALL
    SELECT glottocode, glottocode, 'glottocode' FROM languoids"""

# Known values per languoid and source, counted once at build time. A value is known when
# it has a code ('?' says nothing). A source without own known values is taken from the
# direct dialects (one level down); language_profile follows the same rule.
LANGUOID_FACTS = """
    WITH own AS (
        SELECT v.glottocode, v.source, COUNT(*) AS n
        FROM feature_values v JOIN languoids l USING (glottocode)
        WHERE v.source IN ('wals', 'grambank') AND v.code_id IS NOT NULL
        GROUP BY v.glottocode, v.source),
    dialects AS (
        SELECT d.parent_language_id AS glottocode, v.source, COUNT(*) AS n
        FROM feature_values v JOIN languoids d ON d.glottocode = v.glottocode
        JOIN languoids p ON p.glottocode = d.parent_language_id  -- a known parent only
        WHERE d.level = 'dialect'
          AND v.source IN ('wals', 'grambank') AND v.code_id IS NOT NULL
        GROUP BY d.parent_language_id, v.source),
    pairs AS (
        SELECT glottocode, source FROM own UNION SELECT glottocode, source FROM dialects)
    INSERT INTO languoid_facts
    SELECT p.glottocode, p.source, COALESCE(o.n, 0), COALESCE(d.n, 0)
    FROM pairs p
    LEFT JOIN own o USING (glottocode, source)
    LEFT JOIN dialects d USING (glottocode, source)"""

KNOWN_FACTS = """(SELECT COALESCE(SUM(CASE WHEN c.own > 0 THEN c.own ELSE c.dialects END), 0)
                  FROM languoid_facts c WHERE c.glottocode = l.glottocode)"""

# Tiers: 0 exact code, 1 Glottolog name, 2 name of a WALS or Grambank entry, 3 alternative
# name, 4 name starting with the query. Codes win outright; otherwise languages come before
# dialects and families, then the better tier, then the better documented languoid.
# SQLite takes the bare columns n.name and n.origin from the row that gives MIN(tier),
# so every candidate reports the name it was found by.
CANDIDATES = f"""
    SELECT l.glottocode, l.name, l.level, l.macroarea, f.name, l.iso639_3,
           {KNOWN_FACTS} AS facts, n.name, n.origin,
           MIN(CASE WHEN n.key != :key THEN 4
                    WHEN n.origin IN ('glottocode', 'iso', 'wals_code') THEN 0
                    WHEN n.origin = 'glottolog' THEN 1
                    WHEN n.origin = 'alternative' THEN 3 ELSE 2 END) AS tier
    FROM name_index n
    JOIN languoids l USING (glottocode)
    LEFT JOIN languoids f ON f.glottocode = l.family_id
    WHERE {{condition}}
    GROUP BY l.glottocode
    ORDER BY tier > 0,
             CASE l.level WHEN 'language' THEN 0 WHEN 'dialect' THEN 1 ELSE 2 END,
             tier, facts DESC, l.glottocode
    LIMIT :limit"""
EXACT = CANDIDATES.format(condition="n.key = :key")
# Whole words only: "russian" finds "russian sign", but "russ" does not find "russian".
# The range uses the primary key index.
PREFIX = CANDIDATES.format(condition="n.key >= :key || ' ' AND n.key < :key || '!'")

LANGUOID = f"""
    SELECT l.glottocode, l.name, l.level, l.macroarea, f.name, l.iso639_3, {KNOWN_FACTS}
    FROM languoids l LEFT JOIN languoids f ON f.glottocode = l.family_id
    WHERE l.glottocode = ?"""

FACTS = """
    SELECT v.source, f.local_id, f.name,
           CASE WHEN v.code_id IS NULL AND v.value = '?' THEN NULL
                ELSE COALESCE(c.description, c.name, v.value) END,
           v.code_id IS NOT NULL,
           v.comment, s.name, s.source_language_id, v.glottocode
    FROM feature_values v
    JOIN features f ON f.id = v.feature_id
    JOIN source_languages s
      ON s.source = v.source AND s.source_language_id = v.source_language_id
    LEFT JOIN codes c ON c.id = v.code_id
    WHERE v.glottocode IN ({glottocodes}) AND v.source = ?
    ORDER BY f.rowid, s.name, s.source_language_id"""
OWN_FACTS = FACTS.format(glottocodes="?")
DIALECT_FACTS = FACTS.format(
    glottocodes="SELECT glottocode FROM languoids WHERE parent_language_id = ? "
    "AND level = 'dialect'"
)

# Glottolog codes have a short name ("threatened") and a longer description (scales).
STATUS = f"""
    SELECT f.local_id, COALESCE(c.name || COALESCE(' (' || c.description || ')', ''), v.value)
    FROM feature_values v
    JOIN features f ON f.id = v.feature_id
    LEFT JOIN codes c ON c.id = v.code_id
    WHERE v.glottocode = ? AND v.source = 'glottolog'
      AND f.local_id IN ({", ".join("?" * len(STATUS_FEATURES))})"""


@dataclass(frozen=True)
class Languoid:
    glottocode: str
    name: str
    level: str | None
    macroarea: str | None
    family: str | None
    iso639_3: str | None
    facts: int
    matched_name: str | None = None
    matched_origin: str | None = None


@dataclass(frozen=True)
class Fact:
    """One value of one feature, as recorded by one dataset entry.

    known is True for a coded value. value is None when the source records the feature as
    unknown ('?'); an uncoded value with text keeps the text and has known=False.
    entry and entry_id name the dataset entry; glottocode is the languoid that entry belongs
    to, which differs from the profile's languoid when from_dialect is set.
    main marks facts of the entry with the most known values among the languoid's own
    entries; facts of other entries may disagree with it and are kept on purpose. Facts
    borrowed from dialects are never main: no dialect speaks for the whole language.
    """

    source: str
    feature: str
    name: str
    value: str | None
    known: bool
    comment: str | None
    entry: str
    entry_id: str
    glottocode: str
    from_dialect: bool = False
    main: bool = False

    def __post_init__(self) -> None:
        # SQLite gives 0 and 1; a bool keeps one type per column in tables and JSON
        object.__setattr__(self, "known", bool(self.known))


@dataclass
class Profile:
    languoid: Languoid
    status: dict[str, str | None] = field(default_factory=dict)
    facts: list[Fact] = field(default_factory=list)


def normalize_name(name: str) -> str:
    """Make a lookup key: no diacritics, case folded, punctuation and filler words dropped.

    Removing combining marks also merges letters such as й/и and ё/е; this is intended,
    since users type them inconsistently. Apostrophe-like letters count as punctuation.
    """
    decomposed = unicodedata.normalize("NFKD", name.casefold())
    letters = "".join(char for char in decomposed if not unicodedata.combining(char))
    words = "".join(
        char if char.isalnum() and char not in APOSTROPHES else " " for char in letters
    ).split()
    return " ".join(word for word in words if word not in FILLER_WORDS)


def load_name_index(conn: sqlite3.Connection) -> None:
    """Index every known name and code of every languoid under its normalized key."""
    conn.executemany(
        "INSERT OR IGNORE INTO name_index VALUES (?, ?, ?, ?)",
        (
            (key, glottocode, name, origin)
            for glottocode, name, origin in conn.execute(NAME_SOURCES).fetchall()
            if (key := normalize_name(name))
        ),
    )


def load_languoid_facts(conn: sqlite3.Connection) -> None:
    """Count known values per languoid and source, own and borrowed from dialects."""
    conn.execute("DELETE FROM languoid_facts")
    conn.execute(LANGUOID_FACTS)


def find_languages(conn: sqlite3.Connection, query: str, limit: int = 5) -> list[Languoid]:
    """Return languoids whose name or code matches the query, best candidate first.

    Names that start with the query as a whole word are tried when nothing matches exactly.
    """
    key = normalize_name(query)
    if not key:
        return []
    params = {"key": key, "limit": limit}
    rows = conn.execute(EXACT, params).fetchall() or conn.execute(PREFIX, params).fetchall()
    return [Languoid(*row[:9]) for row in rows]


def _mark_main_entry(facts: list[Fact]) -> list[Fact]:
    """Flag the own entry with the most known values; within a feature it comes first."""
    sizes = Counter(fact.entry_id for fact in facts if fact.known and not fact.from_dialect)
    main = min(sizes, key=lambda entry: (-sizes[entry], entry), default=None)
    features = {feature: i for i, feature in enumerate(dict.fromkeys(f.feature for f in facts))}
    marked = [replace(fact, main=fact.entry_id == main) for fact in facts]
    return sorted(marked, key=lambda f: (features[f.feature], not f.main, -sizes[f.entry_id]))


def language_profile(conn: sqlite3.Connection, glottocode: str) -> Profile | None:
    """Collect status and all WALS and Grambank values recorded for one languoid.

    A source without own known values is filled from the direct dialects, exactly as
    counted in languoid_facts, so the profile always matches the candidate's count.
    """
    row = conn.execute(LANGUOID, (glottocode,)).fetchone()
    if row is None:
        return None
    status = dict(conn.execute(STATUS, (glottocode, *STATUS_FEATURES)).fetchall())
    counts = {
        source: (own, dialects)
        for source, own, dialects in conn.execute(
            "SELECT source, own, dialects FROM languoid_facts WHERE glottocode = ?", (glottocode,)
        )
    }
    facts = []
    for source in PROFILE_SOURCES:
        own, dialects = counts.get(source, (0, 0))
        if own == 0 and dialects > 0:
            rows = conn.execute(DIALECT_FACTS, (glottocode, source))
            found = [Fact(*fact, from_dialect=True) for fact in rows]
        else:
            found = [Fact(*fact) for fact in conn.execute(OWN_FACTS, (glottocode, source))]
        facts += _mark_main_entry(found)
    return Profile(Languoid(*row), status, facts)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Look up languages and show their profiles.")
    parser.add_argument("names", nargs="+", help="names, glottocodes, ISO 639-3 or WALS codes")
    args = parser.parse_args(argv)
    try:
        conn = read_only(DB_PATH)
    except MissingDatabase as error:
        sys.exit(str(error))
    with closing(conn):
        for query in args.names:
            candidates = find_languages(conn, query)
            print(f"\n=== {query!r} -> key {normalize_name(query)!r}")
            for languoid in candidates:
                print(
                    f"  {languoid.glottocode} | {languoid.name} | {languoid.level} | "
                    f"{languoid.family} | {languoid.macroarea} | {languoid.facts} known facts"
                    f" | by {languoid.matched_origin} {languoid.matched_name!r}"
                )
            if not candidates:
                continue
            profile = language_profile(conn, candidates[0].glottocode)
            if profile is None:
                continue
            print(f"  status: {profile.status}")
            for source in PROFILE_SOURCES:
                facts = [fact for fact in profile.facts if fact.source == source]
                entries = list(dict.fromkeys(fact.entry for fact in facts))
                borrowed = " (from dialects)" if any(f.from_dialect for f in facts) else ""
                print(f"  {source}: {len(facts)} values from {entries}{borrowed}")
                for fact in facts[:3]:
                    value = UNKNOWN_LABEL if fact.value is None else fact.value
                    print(f"    {fact.feature} {fact.name}: {value} [{fact.entry}]")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

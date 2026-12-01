"""Turn WALS chapter HTML into typed text blocks with their provenance."""

import re
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass

from bs4 import BeautifulSoup, NavigableString, Tag, XMLParsedAsHTMLWarning
from bs4.element import PreformattedString

from glotto_lens.sources import WALS, CldfArchive, download

HEADINGS = {"h2": 1, "h3": 2, "h4": 3}
CONTAINERS = ("blockquote", "table", "figure")
# Elements that become blocks of their own; a list item keeps only the text outside them.
OWN_BLOCKS = (*HEADINGS, "p", "li", "figcaption", *CONTAINERS)
# Inside an example, these start a new line; inline tags and text continue the line.
LINE_BREAKING = frozenset({"p", "div", "li", "ul", "ol", "table", "blockquote", "dl", "dd", "dt"})
LANGUAGE_LINK = re.compile(r"wals_code_(\w+)")
VALUE_TABLE = re.compile(r"value-table-(\w+)")
# Long chapters (143, 144) open with a list of links to their maps under the heading
# "Table of contents.": the maps have headings and sections of their own.
NAVIGATION = "tableofcontent"


@dataclass(frozen=True)
class Block:
    kind: str  # paragraph | example | values | table | figure
    section: str
    text: str
    languages: tuple[str, ...] = ()
    feature: str | None = None


def _clean(text: str) -> str:
    return " ".join(text.split())


def _is_text(node) -> bool:
    """A text node; comments, CDATA and declarations are not text."""
    return isinstance(node, NavigableString) and not isinstance(node, PreformattedString)


def _rows(element: Tag) -> list[str]:
    rows = []
    for row in element.find_all("tr"):
        cells = [_clean(cell.get_text()) for cell in row.find_all(["td", "th"])]
        line = " ".join(cell for cell in cells if cell)
        if line:
            rows.append(line)
    return rows


def _languages(element: Tag) -> tuple[str, ...]:
    codes = []
    for link in element.find_all("a", class_="Language"):
        match = LANGUAGE_LINK.search(link.get("href", ""))
        if match and match.group(1) not in codes:
            codes.append(match.group(1))
    return tuple(codes)


def _table(element: Tag) -> list[str]:
    """A table line by line: its caption, if any, then its rows."""
    caption = element.find("caption")
    lines = [_clean(caption.get_text())] if caption else []
    return [line for line in lines if line] + _rows(element)


def _lines(element: Tag) -> list[str]:
    """All text of an element in document order, one line per paragraph or table row."""
    lines: list[str] = []
    run: list[str] = []

    def end_line() -> None:
        line = _clean("".join(run))
        run.clear()
        if line:
            lines.append(line)

    for child in element.children:
        if _is_text(child):
            run.append(str(child))
        elif not isinstance(child, Tag):
            continue
        elif child.name == "table":
            end_line()
            lines += _table(child)
        elif child.name in LINE_BREAKING and child.find(LINE_BREAKING):
            end_line()
            lines += _lines(child)
        elif child.name in LINE_BREAKING:
            end_line()
            run.append(child.get_text())
            end_line()
        else:
            run.append(child.get_text())
    end_line()
    return lines


def _example(element: Tag) -> str:
    """The whole example: the numbered first line, glosses, translations, notes."""
    return "\n".join(_lines(element))


def _own_text(element: Tag) -> str:
    """Text of a list item outside nested paragraphs, items and tables (blocks of their own)."""
    parts = []
    for node in element.descendants:
        if _is_text(node) and node.find_parent(OWN_BLOCKS) is element:
            parts.append(str(node))
    return _clean("".join(parts))


def _navigation(element: Tag) -> bool:
    """Whether the element is the table of contents of the chapter or its heading."""
    if element.get("id") == NAVIGATION or element.find_parent(id=NAVIGATION):
        return True
    following = element.find_next_sibling() if element.name in HEADINGS else None
    return following is not None and following.get("id") == NAVIGATION


def _root(html: str) -> Tag:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "html.parser")
    return soup.find(id="description") or soup


def _blocks(root: Tag) -> list[Block]:
    path: dict[int, str] = {}
    blocks = []
    for element in root.find_all(OWN_BLOCKS):
        if element.find_parent(CONTAINERS) and element.name != "figcaption":
            continue
        if element.name == "li" and element.find_parent("p"):
            continue
        if _navigation(element):  # a heading of its own would label the introduction
            continue
        feature = None
        if element.name in HEADINGS:
            level = HEADINGS[element.name]
            path = {key: value for key, value in path.items() if key < level}
            path[level] = _clean(element.get_text())
            continue
        if element.name == "figure":
            continue
        if element.name == "blockquote":
            kind, text = "example", _example(element)
        elif element.name == "table":
            match = VALUE_TABLE.search(element.get("id", ""))
            if match:
                caption = element.find("caption")
                kind, feature = "values", match.group(1)
                text = _clean(caption.get_text()) if caption else ""
            else:
                kind, text = "table", "\n".join(_table(element))
        elif element.name == "figcaption":
            kind, text = "figure", _clean(element.get_text())
        elif element.name == "li":
            kind, text = "paragraph", _own_text(element)
        else:
            kind, text = "paragraph", _clean(element.get_text())
        if text:
            section = " / ".join(path[level] for level in sorted(path))
            blocks.append(Block(kind, section, text, _languages(element), feature))
    return blocks


def parse_chapter(html: str) -> list[Block]:
    """Split one chapter into blocks, keeping the heading path of each block.

    List items are paragraphs; a paragraph inside an item is a block of its own, and an
    item inside a paragraph is part of the paragraph. The table of contents of a chapter
    and its heading are left out: text before the first heading has no section. A chapter
    without any of these elements becomes one paragraph.
    """
    root = _root(html)
    blocks = _blocks(root)
    if not blocks and _clean(root.get_text()):
        blocks.append(Block("paragraph", "", _clean(root.get_text())))
    return blocks


def _kept(node: NavigableString, root: Tag) -> bool | None:
    """Whether parse_chapter keeps a text node: True, False, or None (left out).

    It mirrors parse_chapter: the outermost container decides (an example keeps all its
    text, a table its caption and rows, a figure its caption only); outside containers
    the text of headings, paragraphs and list items is kept. The table of contents of a
    chapter and its heading are left out on purpose and count as neither.
    """
    heading = node.find_parent(list(HEADINGS))
    if node.find_parent(id=NAVIGATION) or (heading is not None and _navigation(heading)):
        return None
    containers = [parent for parent in node.parents if parent.name in CONTAINERS]
    if containers:
        outer = containers[-1]
        if outer.name == "blockquote":
            return True
        if outer.name == "figure":
            return node.find_parent("figcaption") is not None
        if node.find_parent("caption"):
            return True
        if VALUE_TABLE.search(outer.get("id", "")):
            return None  # rows, or the placeholder that stands for them
        return node.find_parent("tr") is not None
    return node.find_parent([*HEADINGS, "p", "li", "figcaption"]) is not None


def text_coverage(html: str) -> tuple[int, list[str]]:
    """Characters of the chapter text that parse_chapter keeps, and the text it loses.

    Characters are counted without whitespace. Rows of value tables are left out on
    purpose (feature cards give the distribution) and count as neither, as does the table
    of contents of a chapter (it repeats the headings of its maps).
    """
    root = _root(html)
    whole_text = not _blocks(root)  # parse_chapter keeps it all as one paragraph
    kept, lost = 0, []
    for node in root.find_all(string=True):
        size = len("".join(node.split())) if _is_text(node) else 0
        if not size:
            continue
        status = True if whole_text else _kept(node, root)
        if status:
            kept += size
        elif status is False:
            lost.append(_clean(node))
    return kept, lost


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    with CldfArchive(download(WALS)) as cldf:
        paths = sorted(path for path in cldf.members if path.endswith(".html"))
        pages = {path: cldf.text(path) for path in paths}
    kinds: Counter[str] = Counter()
    chars: Counter[str] = Counter()
    copies = defaultdict(list)
    linked = set()
    coverage = {}
    for path in paths:
        coverage[path] = text_coverage(pages[path])
        blocks = parse_chapter(pages[path])
        copies[tuple(blocks)].append(path)
        for block in blocks:
            kinds[block.kind] += 1
            chars[block.kind] += len(block.text)
            linked.update(block.languages)

    print("kind | blocks | characters")
    for kind, count in kinds.most_common():
        print(f"  {kind} | {count} | {chars[kind]}")
    print(f"Chapters: {len(paths)}, unique texts: {len(copies)}, linked languages: {len(linked)}")
    for group in copies.values():
        if len(group) > 1:
            print("  identical: " + ", ".join(group))

    def share(kept: int, lost: list[str]) -> float:
        lost_size = sum(len("".join(text.split())) for text in lost)
        return 100 * kept / (kept + lost_size) if kept + lost_size else 100.0

    kept = sum(k for k, _ in coverage.values())
    lost = [text for _, texts in coverage.values() for text in texts]
    print(
        f"\nText kept (characters without spaces; value table rows left out on purpose):"
        f" {share(kept, lost):.2f}%, lost {len(lost)} pieces in"
        f" {sum(1 for _, texts in coverage.values() if texts)} chapters"
    )
    for path in sorted(coverage, key=lambda p: share(*coverage[p]))[:10]:
        if coverage[path][1]:
            sample = " | ".join(coverage[path][1])[:200]
            print(f"  {path}: {share(*coverage[path]):.1f}% kept; lost: {sample}")

    print("\nFirst blocks of chapter 81")
    for block in parse_chapter(pages["docs/chapter_81.html"])[:8]:
        print(f"\n[{block.kind}] {block.section} {block.languages}\n{block.text}")

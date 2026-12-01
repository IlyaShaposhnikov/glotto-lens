"""Answer a question: rewrite it for search, collect evidence, let the model answer.

The pipeline has three steps:
1. the model turns the question (in any language) into a language name and an English
   search query in typological terms;
2. retrieval collects labelled evidence for that query and language (context.py);
3. the model answers from the evidence only, citing labels such as [V1] and [T2].
Citations are then checked against the evidence: a label the context does not contain is
marked in the answer text and listed separately instead of being shown as a source.
"""

import argparse
import hashlib
import json
import re
import sqlite3
import sys
import time
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path

from glotto_lens import prompts
from glotto_lens.context import (
    SETTING,
    Citation,
    Context,
    build_context,
    citations,
    render_context,
)
from glotto_lens.documents import RELEASES
from glotto_lens.langid import BY_FUNCTION_WORDS, NAMES, confident_language
from glotto_lens.llm import APIS, CachedModel, ChatModel, Completion, ModelError, YandexModel
from glotto_lens.sources import DATA_DIR, DB_PATH, MissingDatabase, read_only

ANSWER_LOG = DATA_DIR / "answers.jsonl"
BRACKETS = re.compile(r"\[([^\[\]]+)\]")
# V1, v 1, or a range V2–V5 (also V2-5); not a letter that ends a word: [at 3 sites] has no T3
LABEL = re.compile(
    r"(?<![^\W\d_])([VT])\s?(\d+)(?:\s*[-–—]\s*(?P<last>(?:\1\s?)?(\d+)))?", re.IGNORECASE
)
MAX_RANGE = 50  # a longer "range" is read as its two ends only
NO_LANGUAGE = frozenset({"null", "none", "unknown", "n/a", "na", "-", "нет"})


# part of every cache key: the LangChain chain uses the same limits to share the cache
REWRITE_MAX_TOKENS = 200
ANSWER_MAX_TOKENS = 1000


@dataclass(frozen=True)
class Rewrite:
    language: str | None
    query: str
    ok: bool = True  # False: the model's output could not be read, the question is searched
    # the language to answer in: read from the question when certain, else as the model named it
    question_language: str | None = None


@dataclass
class Answer:
    question: str
    rewrite: Rewrite
    context: Context
    text: str
    cited: list[Citation] = field(default_factory=list)
    invalid_labels: list[str] = field(default_factory=list)
    completions: list[Completion] = field(default_factory=list)

    @property
    def tokens(self) -> tuple[int, int]:
        """Input and output tokens of the calls that were not served from the cache."""
        fresh = [c for c in self.completions if not c.cached]
        return sum(c.input_tokens for c in fresh), sum(c.output_tokens for c in fresh)

    @property
    def complete(self) -> bool:
        """Whether the final answer was finished (the rewrite has its own flag)."""
        return self.completions[-1].complete if self.completions else True


def first_json_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict):
            return value
        start = text.find("{", start + 1)
    return None


def parse_rewrite(text: str, question: str) -> Rewrite:
    """Read the model's JSON; fall back to searching the question as it is."""
    data = first_json_object(text)
    if data is None:
        return Rewrite(language=None, query=question, ok=False)
    language, query = data.get("language"), data.get("query")
    language = language.strip() if isinstance(language, str) else None
    if not language or language.casefold() in NO_LANGUAGE:
        language = None
    written_in = language_name(data.get("question_language"))
    if not isinstance(query, str) or not query.strip():
        return Rewrite(language=language, query=question, ok=False, question_language=written_in)
    return Rewrite(language=language, query=query.strip(), question_language=written_in)


# A language name as the rewrite step gives it; anything else is dropped, so a question
# cannot smuggle an instruction into the answer prompt through this field.
LANGUAGE_NAME = re.compile(r"[^\W\d_][^\W\d_ '()-]*(?:[ '()-]+[^\W\d_]+)*\)?")


def language_name(value) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if len(value) > 40 or len(value.split()) > 4 or not LANGUAGE_NAME.fullmatch(value):
        return None
    return value


KNOWN_LANGUAGES = frozenset(name.casefold() for name in NAMES.values())


def answer_language(question: str, rewrite: Rewrite) -> str | None:
    """The language to answer in: read from the question itself when it is unambiguous,
    otherwise as the rewrite step named it.

    The reading wins over the rewrite step, which took Portuguese and Italian for Spanish
    and a Chinese question about Japanese for Japanese. But function words read a Dutch,
    Catalan or Polish question as English, French or Italian: when the rewrite step names
    a language the reading does not know, that name stands against such a reading.
    """
    named = rewrite.question_language
    read = confident_language(question)
    if read is None:
        return named
    if read in BY_FUNCTION_WORDS and named and named.casefold() not in KNOWN_LANGUAGES:
        return named
    return read


def answer_prompt(question: str, context: Context, question_language: str | None) -> str:
    """The user prompt of the answer step, shared with the LangChain chain."""
    user = prompts.ANSWER_USER.format(
        question=prompts.escape_tags(question),
        evidence=prompts.escape_tags(render_context(context)),
    )
    if question_language:
        user += prompts.ANSWER_IN.format(language=question_language)
    return user


def _range_labels(match: re.Match) -> list[str]:
    """The labels one LABEL match cites: [V2–V5] cites V2, V3, V4 and V5."""
    letter, first, last = match.group(1).upper(), match.group(2), match.group(4)
    if last is None:
        return [letter + first]
    if int(first) < int(last) <= int(first) + MAX_RANGE:
        return [f"{letter}{number}" for number in range(int(first), int(last) + 1)]
    return [letter + first, letter + last]


def cited_labels(text: str) -> list[str]:
    """Labels in square brackets, also in lists such as [V1, T2] or [V1; see T2].

    Labels are normalized to the form of the evidence: [v 1] counts as V1, and a range
    [V2–V5] cites every label from V2 to V5.
    """
    labels = []
    for group in BRACKETS.findall(text):
        for match in LABEL.finditer(group):
            labels += _range_labels(match)
    return list(dict.fromkeys(labels))


def label_spans(text: str) -> list[tuple[int, int, str]]:
    """Every written label with its place in the text: (start, end, normalized label).

    The same reading as cited_labels, so whatever counts as a citation can be linked:
    [V1, T2] gives two spans, [v 1] one span with the label V1. A range [V2–V5] gives its
    two ends (V2 and V5); the labels between them are cited but not written.
    """
    spans = []
    for group in BRACKETS.finditer(text):
        offset = group.start(1)
        for match in LABEL.finditer(group.group(1)):
            letter = match.group(1).upper()
            spans.append((offset + match.start(), offset + match.end(2), letter + match.group(2)))
            if match.group("last") is not None:
                start, end = match.span("last")
                spans.append((offset + start, offset + end, letter + match.group(4)))
    return spans


def check_citations(text: str, context: Context) -> tuple[list[Citation], list[str]]:
    """Split the labels cited in the answer into known evidence and unknown labels."""
    known = citations(context)
    labels = cited_labels(text)
    return [known[label] for label in labels if label in known], [
        label for label in labels if label not in known
    ]


def mark_invalid(text: str, invalid: list[str]) -> str:
    """Flag unknown labels inside the answer text: [V9] becomes [V9?]."""
    if not invalid:
        return text
    # Match the labels as the model wrote them: [v 9] is the invalid label V9 too.
    variants = [rf"{label[0]}\s?{label[1:]}" for label in invalid]
    pattern = re.compile(r"\b(" + "|".join(variants) + r")\b(?!\?)", re.IGNORECASE)
    return BRACKETS.sub(lambda match: "[" + pattern.sub(r"\1?", match.group(1)) + "]", text)


def retrieve(
    conn: sqlite3.Connection,
    model: ChatModel,
    question: str,
    language: str | None = None,
    embedder=SETTING,
) -> tuple[Rewrite, Context, Completion]:
    """Steps 1 and 2: rewrite the question and collect the evidence for it.
    embedder: as in build_context (default: the module setting the CLI uses)."""
    safe_question = prompts.escape_tags(question)
    rewrite_call = model.complete(
        prompts.REWRITE_SYSTEM,
        prompts.REWRITE_USER.format(question=safe_question),
        max_tokens=REWRITE_MAX_TOKENS,
    )
    rewrite = parse_rewrite(rewrite_call.text, question)
    # the same reading for answers and retrieval-only runs, so reports agree
    rewrite = replace(rewrite, question_language=answer_language(question, rewrite))
    if language:  # keeps question_language: the answer is still in the question's language
        rewrite = replace(rewrite, language=language)
    context = build_context(conn, rewrite.query, rewrite.language, embedder=embedder)
    return rewrite, context, rewrite_call


def answer_question(
    conn: sqlite3.Connection,
    model: ChatModel,
    question: str,
    language: str | None = None,
    rewrite_model: ChatModel | None = None,
    embedder=SETTING,
) -> Answer:
    """Run the whole pipeline; an explicit language overrides the one the model finds.

    rewrite_model (default: model) does step 1. Keeping it fixed while the answer model
    changes gives every model the same evidence, so their answers can be compared.
    """
    rewrite, context, rewrite_call = retrieve(
        conn, rewrite_model or model, question, language, embedder
    )
    answer_call = model.complete(
        prompts.ANSWER_SYSTEM,
        answer_prompt(question, context, rewrite.question_language),
        max_tokens=ANSWER_MAX_TOKENS,
    )
    cited, invalid = check_citations(answer_call.text, context)
    text = mark_invalid(answer_call.text, invalid)
    return Answer(question, rewrite, context, text, cited, invalid, [rewrite_call, answer_call])


def render_answer(answer: Answer, show_context: bool = False) -> str:
    lines = [f"Search: {answer.rewrite.query!r}, about: {answer.rewrite.language!r}"]
    if answer.rewrite.question_language:
        lines.append(f"Answer in: {answer.rewrite.question_language}")
    if not answer.rewrite.ok:
        lines.append("Warning: the rewrite could not be read; the question was searched as is.")
    lines += ["", answer.text.strip(), ""]
    if not answer.complete:
        reason = answer.completions[-1].stop_reason or "unknown reason"
        lines.append(f"Warning: the model stopped early ({reason}); the answer may be cut.")
    if not answer.cited and citations(answer.context):
        lines.append("Warning: the answer cites no evidence.")
    if answer.cited:
        lines.append("Sources:")
        lines += [f"[{c.label}] {c.title} {c.url}" for c in answer.cited]
    if answer.invalid_labels:
        labels = ", ".join(answer.invalid_labels)
        lines.append(f"Labels not found in the evidence (marked with ?): {labels}")
    input_tokens, output_tokens = answer.tokens
    cached = sum(c.cached for c in answer.completions)
    lines.append(
        f"\nTokens: {input_tokens} in, {output_tokens} out; "
        f"{cached} of {len(answer.completions)} calls from cache"
    )
    if show_context:
        lines += ["", "=" * 40, render_context(answer.context)]
    return "\n".join(lines)


def log_answer(answer: Answer, model_name: str, path: Path | None = None) -> None:
    """Append the question, the retrieval decisions and the answer to a JSONL log."""
    path = path or ANSWER_LOG
    languoid = answer.context.languoid
    evidence = render_context(answer.context)
    record = {
        "time": time.time(),
        "model": model_name,
        "data": RELEASES,
        "question": answer.question,
        "rewrite": {
            "language": answer.rewrite.language,
            "query": answer.rewrite.query,
            "question_language": answer.rewrite.question_language,
        },
        "rewrite_ok": answer.rewrite.ok,
        # the model that rewrote the question (the first call) and how features were ranked
        "rewrite_model": answer.completions[0].model if answer.completions else None,
        "search": answer.context.search,
        "glottocode": languoid.glottocode if languoid else None,
        "features": [evidence.feature_id for evidence in answer.context.evidence],
        "documents": [hit.document_id for hit in answer.context.hits],
        "evidence_sha256": hashlib.sha256(evidence.encode("utf-8")).hexdigest(),
        "cited": [
            {"label": c.label, "title": c.title, "url": c.url, "feature": c.feature_id}
            for c in answer.cited
        ],
        "invalid": answer.invalid_labels,
        "complete": answer.complete,
        "tokens": answer.tokens,
        "answer": answer.text,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None, model: ChatModel | None = None) -> None:
    parser = argparse.ArgumentParser(description="Answer a question about a language.")
    parser.add_argument("question", help="question in any language")
    parser.add_argument("-l", "--language", help="language name or code, overrides detection")
    parser.add_argument("-m", "--model", help="model name, e.g. aliceai-llm")
    parser.add_argument("--show-context", action="store_true", help="print the evidence too")
    parser.add_argument("--no-cache", action="store_true", help="always call the model")
    parser.add_argument("--api", choices=APIS, help="AI Studio API to call (default: responses)")
    parser.add_argument(
        "--reasoning-effort", help='for reasoning models, e.g. "none" to answer without reasoning'
    )
    parser.add_argument(
        "--hybrid", action="store_true", help="BM25 and embeddings (needs 'glotto-lens embed')"
    )
    args = parser.parse_args(argv)
    try:
        conn = read_only(DB_PATH)
    except MissingDatabase as error:
        sys.exit(str(error))
    with closing(conn):
        embedder = None
        try:  # every check before the first paid call
            if args.hybrid:
                from glotto_lens.vectors import check_ready, default_embedder

                embedder = default_embedder()
                check_ready(conn, embedder.name)
            model = model or CachedModel(
                YandexModel(args.model, api=args.api, reasoning_effort=args.reasoning_effort),
                use_cache=not args.no_cache,
            )
        except (RuntimeError, ValueError) as error:  # no key, a bad YANDEX_TIMEOUT, no vectors
            sys.exit(str(error))
        try:
            answer = answer_question(conn, model, args.question, args.language, embedder=embedder)
        except ModelError as error:
            sys.exit(f"The model call failed: {error}")
        except RuntimeError as error:  # e.g. --hybrid before 'glotto-lens embed'
            sys.exit(str(error))
        log_answer(answer, model.name)
        print(render_answer(answer, args.show_context))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

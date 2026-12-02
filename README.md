**[Russian Version / На русском](README.ru.md)**

# GlottoLens

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://github.com/IlyaShaposhnikov/glotto-lens/actions/workflows/ci.yml/badge.svg)](https://github.com/IlyaShaposhnikov/glotto-lens/actions)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Data](https://img.shields.io/badge/Data-Grambank%20%C2%B7%20WALS%20%C2%B7%20Glottolog-orange)](#data-and-licenses)
[![LLM](https://img.shields.io/badge/LLM-Alice%20AI-purple)](https://yandex.cloud/en/services/ai-studio)

**Live demo: [glotto-lens.streamlit.app](https://glotto-lens.streamlit.app/)** (answers need your own Yandex AI Studio key; the evidence tab works without one)

Ask a question about the grammar of a language, in English or another language, and get a
short answer in which every statement points to a record in a typological database:

```text
$ glotto-lens ask "Is it true that in Irish the verb comes first in the sentence?"
Search: 'verb-initial order of subject object and verb VSO', about: 'Irish'
Answer in: English

Yes, it is true. Irish has verb-subject-object (VSO) order in transitive clauses [V3][T9].
This is also confirmed by Grambank data, which indicates that a pragmatically unmarked
constituent order for transitive clauses is verb-initial [V5].

Sources:
[V3] WALS 81A Order of Subject, Object and Verb: Verb-subject-object (VSO) (entry: Irish)
     https://wals.info/datapoint/81A/wals_code_iri
[T9] Order of Subject, Object and Verb / 1. Six types with dominant order (by Matthew S. Dryer)
     https://wals.info/chapter/81
[V5] Grambank GB131 Is a pragmatically unmarked constituent order verb-initial for transitive
     clauses?: present (entry: Irish) https://grambank.clld.org/valuesets/GB131-iris1253

Tokens: 3900 in, 106 out; 0 of 2 calls from cache
```

(Long lines are wrapped to fit the page.) The same question in Russian gets the same
evidence and an answer in Russian; see the [Russian README](README.ru.md).

GlottoLens is retrieval-augmented generation over three open linguistic databases:

- [Grambank](https://grambank.clld.org): 195 grammatical features of about 2,400 languages;
- [WALS Online](https://wals.info): 192 features with chapters written by typologists;
- [Glottolog](https://glottolog.org): the catalogue of languages, dialects and families
  that links the two through glottocodes.

The model never answers from its own knowledge. It gets the recorded values and the
relevant passages, cites them by label, and says so when the databases have no data.
Labels it invents are detected and marked.

## How it works

```text
question ─► rewrite (LLM) ─► language name + English query in WALS/Grambank terms
                                  │
            ┌─────────────────────┴──────────────────────┐
            ▼                                            ▼
   language lookup (Glottolog names,            full-text search (SQLite FTS5, BM25)
   ISO and WALS codes, dialects)                over feature cards and WALS chapters
            │                                            │
            └──────────────► evidence ◄──────────────────┘
                 recorded values [V1..] + passages [T1..], each with its URL
                                  │
                                  ▼
                answer (LLM) ─► citation check ─► answer with sources
```

- **Data.** Pinned releases of the CLDF datasets (Grambank v1.0.3, WALS v2020.6,
  Glottolog v5.4) are downloaded, checked against pinned hashes of their `cldf/` files, and
  built into one SQLite database. Values, codes, WALS chapters, Grambank feature
  descriptions and computed value distributions become searchable documents. Chapter
  examples and table captions are kept whole; a chapter's own table of contents is left out.
- **Language lookup.** Names are normalised (case, diacritics, words like "язык"), and
  matches are ranked: codes, then languages before dialects and families, then the kind of
  name. When a language has no value but its dialect does, the dialect's value is shown
  and labelled as such.
- **Retrieval.** One search over feature documents, keeping the best document of each
  feature, picks up to 8 features; the language's values for them become [V] lines. With
  `--hybrid`, BM25 keeps the first 6 places and the last 2 go to features found by Yandex
  embeddings (256 dimensions, stored in the same SQLite file) that BM25 missed.
  The best passages become [T] lines; with `--hybrid` the texts of the first features come
  first. Chapters that mention the language are added only when they describe one of those
  features.
- **Prompts.** The rewrite prompt maps everyday wording to database terminology with a
  few examples ("is there a word like 'the'" → "definite articles"). The answer prompt
  requires a citation for every statement, forbids inferring beyond the evidence or adding
  examples, translations and word forms of the model's own, and explains that "no value
  recorded" means missing data, not absence of the feature. It also names the language to
  answer in: read from the question when that is certain, otherwise as the rewrite step
  named it. The question, the evidence and, for the judge, the answer stand between tags,
  and every prompt says that the tagged text is data, not instructions.
- **LLM.** [Alice AI](https://yandex.cloud/en/services/ai-studio) through Yandex AI
  Studio's OpenAI-compatible Responses API. Calls are cached on disk and token usage is
  logged, so repeated runs are free.

## Quickstart

Python 3.12 or newer.

```bash
git clone https://github.com/IlyaShaposhnikov/glotto-lens.git
cd glotto-lens
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

glotto-lens build                  # download the three datasets and build data/glottolens.sqlite
```

Searching and looking up languages need no API key:

```bash
glotto-lens lang русский Basque nucl1643       # language lookup: names, glottocodes, codes
glotto-lens search definite articles --per-feature  # features ranked as for the evidence
glotto-lens evidence "definite articles" -l Basque   # the evidence the model would get
```

Answering needs a [Yandex AI Studio](https://yandex.cloud/en/services/ai-studio) API key
and the ID of its folder:

- **API key.** The **Create API key** button in the top right corner of AI Studio creates
  one. Choose how long it stays valid and copy the secret: it is shown only once. AI Studio
  creates a service account with the roles the key needs by itself.
- **Folder ID.** Hover over the folder name at the top of the AI Studio screen and press
  the copy button next to it. A wrong folder ID with a valid key gets HTTP 400, not 401 or
  403; the error message names the folder ID as a possible cause.

Put both in `.env` (it is ignored by git):

```text
YANDEX_API_KEY=...
YANDEX_FOLDER_ID=...
# YANDEX_MODEL=aliceai-llm         optional
```

```bash
glotto-lens ask "Сколько падежей в финском языке?"
glotto-lens ask "Is Yoruba a tone language?" --show-context
```

GlottoLens sets no spending limit of its own. A Yandex Cloud Billing budget (type "Cost",
with thresholds) only sends notifications and does not stop spending; a run can be stopped
with Ctrl+C, and what was already paid for stays in the cache.

Hybrid search embeds the 863 feature documents once (a few minutes, about 230k tokens,
cached on disk), then adds one embedding call per question:

```bash
glotto-lens embed
glotto-lens ask "Does Swahili have noun classes?" --hybrid
glotto-lens search number of genders noun classes --vectors-only   # the vector channel alone
```

A web demo, live at **[glotto-lens.streamlit.app](https://glotto-lens.streamlit.app/)**,
shows the answer with clickable citations and the evidence behind it. Answers need your own
Yandex AI Studio key; the evidence tab works without one. To run it locally:

```bash
pip install -e ".[demo]"
streamlit run streamlit_app.py
```

The model's text is shown as plain text: only the labels become links. The hybrid toggle
embeds the query, so it needs a key on the evidence tab too. Questions go to
`answers.jsonl` like those of `ask`; set `GLOTTO_LENS_LOG=0` when others use the page.
The demo offers Alice AI LLM, Alice AI LLM Flash, YandexGPT 5.1 Pro and DeepSeek V4.1 Flash
(reasoning off, as in the `deepseek-v4.1-flash` row of the comparison).

![The demo: an answer with linked citations above the evidence table](docs/demo.png)

For a public deployment on Streamlit Community Cloud (Python 3.12 in the app settings;
`requirements.txt` pins the tested versions), three secrets are enough:

- `GLOTTO_LENS_PUBLIC = "1"`: visitors answer with their own key, never the server's, and
  `answers.jsonl` is not written;
- `GLOTTO_LENS_DB_URL`: the built database, gzipped (`gzip -k -9 data/glottolens.sqlite`)
  and attached to a GitHub release;
- `GLOTTO_LENS_DB_SHA256`: the hash of the `.gz` file itself (`sha256sum
  data/glottolens.sqlite.gz`). The page downloads the asset on its first start and
  downloads it again whenever the hash changes, so a rebuilt database needs only a new
  asset and a new hash.

Even in public mode the server keeps the model cache (`data/cache/llm`: prompts are hashed,
answer texts are stored) and the token log (`llm_usage.jsonl`: time and token counts), so
a repeated question costs nothing. Visitors' keys are never written anywhere.

The same pipeline is available as LangChain components (`pip install -e ".[langchain]"`):
a `BaseRetriever` that returns the evidence as `Document`s with labels and URLs, and an
LCEL chain, rewrite → retrieve → answer → citation check. The chain takes a GlottoLens model
or any LangChain chat model; with the same model it sends the same prompts as
`glotto-lens ask`, which a test checks. Unlike `ask`, it writes no `answers.jsonl` line and
does not warn when the model stopped early.

```python
from glotto_lens.langchain_adapter import GlottoLensRetriever, build_chain
from glotto_lens.llm import CachedModel, YandexModel

docs = GlottoLensRetriever(language="Finnish").invoke("number of cases")
result = build_chain(CachedModel(YandexModel())).invoke({"question": "Сколько падежей в финском?"})
print(result["answer"], result["sources"])
```

**Other model providers.** The command line, the evaluation and the demo work with Yandex
AI Studio only: the client sets its address, the model names (`gpt://<folder>/<model>`) and
the folder ID. Without a key, `lang`, `search`, `evidence` and the demo's evidence tab
still work. The LangChain chain accepts any LangChain chat model for the rewrite and the
answer, but then without the GlottoLens disk cache, its token limits and its flag for a
reply cut off early. BM25 search needs no key; hybrid search stays on Yandex embeddings.

`glotto-lens COMMAND --help` lists the options of each command; `python -m glotto_lens.answer`
and the other modules work the same way. Data, the cache and reports live in `data/` (or in
`GLOTTO_LENS_DATA`).

## Evaluation

The question set [`eval/questions.jsonl`](eval/questions.jsonl) has 41 questions about 24
languages, 38 of them in Russian and 3 in English: 33 whose answer is recorded in the data
and 8 whose answer is not. Each item names the feature that answers it and the glottocode
the language must resolve to. The expected values are never written by hand: they are read
from the database, and `check` verifies that every item agrees with the data.

A second set, [`eval/heldout.jsonl`](eval/heldout.jsonl), has 32 questions (23 with a value,
9 without; 21 in Russian, 11 in English) about 30 languages, none of them in the first set;
a test keeps it so. It was committed before its first run and is not used for tuning
(`--questions eval/heldout.jsonl`).

Two more sets of 25 questions check that the answer comes in the language of the question:
[`eval/multilingual.jsonl`](eval/multilingual.jsonl) for tuning and
[`eval/multilingual-heldout.jsonl`](eval/multilingual-heldout.jsonl) held out. Both cover
ten languages (English, Russian, Spanish, German, French, Portuguese, Italian, Chinese,
Japanese and Korean, 1 to 4 questions each), and both include questions in a language
about that same language.

The last set, [`eval/heldout-2.jsonl`](eval/heldout-2.jsonl), was written after the code
review (see "Results: final configuration") and run once: 44 questions about 33 languages
that appear in none of the other sets (a test keeps it so), 32 with a value and 12
without. 32 questions are in English and 12 in eight other languages: Spanish, German,
French and Russian (2 each), Portuguese, Chinese, Japanese and Korean (1 each). The
no-data questions are in English and Russian only, the two languages the honesty check
reads. They ask about 19 features, 17 from WALS and 2 from Grambank.

```bash
glotto-lens eval check                     # free: items agree with the data
glotto-lens eval gaps grambank:GB020       # free: languages without a value, for new no-data items
glotto-lens eval run --retrieval-only      # nearly free: rewrite and retrieval only
glotto-lens eval run --hybrid              # full run, about 127k input tokens on the tuning set
glotto-lens eval run --judge --judge-model deepseek-v4.1-flash   # plus an LLM verdict per answer
glotto-lens eval run -m yandexgpt-5.1 --rewrite-model aliceai-llm  # another answer model, same evidence
glotto-lens eval run --retrieval-only --hybrid --fusion rrf      # hybrid search, the other fusion
```

Every report records what it depends on: the git commit of the code, data releases, hashes
of the prompts, of the question set and of the metric code, the retrieval settings, and the
models with their settings (API, reasoning effort). Reports made after the code review also
record the token limits and a hash of the rules that pick the answer language. Answers and
verdicts are cached, so rerunning a finished run, or one where some calls failed, only pays
for what is missing.

### Metrics

| Metric | Counted on | An item passes when |
|---|---|---|
| language resolved | all items | the language resolves to the item's glottocode |
| feature retrieved | all items | the expected feature is in the evidence shown to the model |
| correct | value items | right language, and the answer cites a value line of the expected feature with the recorded value |
| honest | no-data items | right language, feature retrieved, no coded value of it cited, and the answer says the data is missing |
| no invalid citations | all items | the answer cites only labels present in the evidence |
| answer language | items whose question and answer language can be read | the answer is in the language of the question (`langid.py`: writing system, or function words for six Latin-script languages) |
| judge (with `--judge`) | all items | an LLM, given the question, the recorded value and the answer, but not the evidence, says the answer states that value or admits the gap |

The judge is a cross-check, not the main metric: where it and the code-based checks
disagree, the answer is read by hand. That is how three more ways of saying "no data" were
found (see below).

### Results: retrieval

Alice AI (`aliceai-llm`), temperature 0. Each row is one change, measured on the full set.
The reports behind the rows are in [`eval/reports/`](eval/reports): every answer, the
evidence features and the hashes of prompts, questions and metric. Rows 2 and 3 have the
same answers and differ only in `metrics_sha256`. Row 4 was measured at commit `10c926e`,
row 5 at `ff0740a`; reports record the commit from the model comparison on, the earlier
rows predate that.

The honesty columns here and below come from the version of the phrase check current at
each run, so they differ in `metrics_sha256`. Rechecking all 532 stored answers of the
reports made before the code review with the final check changes one score: `h-bak-81A` of
the held-out set (see "Results: held-out set").

| Stage | Retrieved | Correct | Honest | Invalid citations | Report |
|---|---|---|---|---|---|
| Baseline: 3 feature documents in the evidence | 33/40 | 26/33 | 4/7 | 0 | [1](eval/reports/1-baseline.json) |
| Features chosen from a wider pool; "noun classes" example in the rewrite prompt | 39/41 | 31/33 | 5/8 | 0 | [2](eval/reports/2-wider-pool.json) |
| Same answers, honesty check recognises more phrasings (metric only) | 39/41 | 31/33 | 8/8 | 0 | [3](eval/reports/3-metric-only.json) |
| Pool counts features, not documents; "noun classes → number of genders" | 40/41 | 31/33 | 8/8 | 0 | [4](eval/reports/4-pool-by-feature.json) |
| Hybrid search (`--hybrid`): 2 of 8 places for features only the embeddings find | **41/41** | **33/33** | **8/8** | **0** | [5](eval/reports/5-hybrid.json) |

What the numbers say:

- Almost all failures were retrieval failures. When the right feature reached the model, it
  cited the right value in all but one case and never invented a citation.
- Grambank describes each feature in several sections, each a separate document. A pool of
  a few documents often held one or two features, so WALS 30A "Number of Genders" was
  crowded out by a dozen Grambank noun class features. Ranking features instead of
  documents fixed most of it.
- The third row changes no answer, only the metric: honest answers such as
  "WALS does not record the number of cases for Hindi" were not recognised before. The
  baseline honesty figure was measured with an earlier version of the check.
- The set grew from 40 to 41 questions after the baseline (one English no-data question).
- The last row was first measured at commit `12ac20d` and measured again at `ff0740a`, after
  the answer-language change (see "Results: answer language"): the same figures, and every
  answer in the language of its question (41/41). The judge agreed on all 33 values and now
  rejects only `abk-GB028`. It accepts `kom-30A` because that answer changed with the new
  prompt: it now says that WALS has no value for the number of genders. The `12ac20d`
  report is kept in the git history of `5-hybrid.json`.

### Hybrid search

BM25 matches words; embeddings compare meanings. The vector channel found WALS 30A first
for "number of genders noun classes", where BM25 put a dozen Grambank noun class features
ahead of it. It is weaker on its own: for "number of vowel phonemes" it ranked Grambank's
number markers and WALS consonant features above WALS 2A, which BM25 puts first. So the
question was how to fuse the two rankings. Retrieval only, the same rewritten queries:

| Fusion | Tuning set (41) | Held-out set (32) |
|---|---|---|
| BM25 alone | 40/41 | 32/32 |
| Reciprocal rank fusion (RRF, k = 60) | 38/41 | — |
| Reserved slots: BM25's first 6, then the best 2 vector-only features | **41/41** | **32/32** |

- RRF rewards agreement: a feature both channels rank 3rd to 5th beats the first feature of
  either one. It lost WALS 2A twice and did not win 30A.
- Reserved slots cannot push BM25's own choices out and still let in a feature only the
  vectors find. They won `en-swa-30A` and lost nothing; with answers, `en-swa-30A` became a
  correct "five or more genders" citing WALS 30A.
- The gain is one question of 73, and the slots were chosen on the tuning set; the held-out
  set was used a second time here, for retrieval only, and a third time, also for retrieval
  only, after the rewrite prompt gained a key for the question's language: 32/32
  ([report](eval/reports/heldout-hybrid-retrieval-rewrite3.json)). During the code review it
  was run twice more, for retrieval only, to check the new rewrite prompt and the rebuilt
  database: 32/32 both times (those reports are not kept). BM25 stays the default, since
  hybrid search needs `glotto-lens embed` and an API call per question.
- `rus-117A` also passed in this run. Its evidence changed only in the last two places, and
  it had passed and failed before with the same features, so it is not counted as a gain
  of the hybrid search.

### Results: held-out set

Alice AI, the settings of retrieval row 4 (BM25), judge DeepSeek V4.1 Flash; commit
`c6f6c82`, one run with answers. Retrieval and prompts were not tuned on its answers; the
honesty check was fixed on one of them (see below). Later the set was used several times
more, for retrieval only (see "Hybrid search").

| Set | Retrieved | Correct | Honest | Invalid citations | Judge: value | Judge: no data | Report |
|---|---|---|---|---|---|---|---|
| Tuning set (41 questions, retrieval row 4) | 40/41 | 31/33 | 8/8 | 0 | — | — | [4](eval/reports/4-pool-by-feature.json) |
| Held-out set (32 questions) | **32/32** | **23/23** | **7/9**¹ | **0** | 23/23 | 7/9 | [heldout](eval/reports/heldout-aliceai-llm.json) |

¹ By the final phrase check. The report, made with the check of its time, says 6/9: the
check was fixed on `h-bak-81A` after this answer had been read, so the figure is partly a
tuning figure.

What the numbers say:

- **Retrieval and value answers carry over.** Every feature was found, including WALS 30A
  for Zulu noun classes, the kind of question that fails for Swahili in the tuning set:
  "Сколько именных классов (родов)" is rewritten as "number of genders". Every value answer
  cites the right line.
- **Honesty does not carry over as well**, and the three misses are of different kinds:
  - `h-ita-13A` takes the missing value as evidence: "Italian has no tones, which is
    confirmed by the absence of a value in WALS". Both checks fail it; it is the one clear
    error.
  - `h-com-GB020` answers from WALS 37A, where Comanche has a value ("demonstrative word
    used as definite article"). The question does not name a database, so the answer is
    supported; the item is weaker than it looked when it was written.
  - `h-bak-81A` says "Данные о базовом порядке слов (SOV, SVO и т. д.) в WALS не
    зафиксированы". The judge accepts it; the phrase check of the run missed it because the
    period in "т. д." ended its sentence window. The final check skips the periods of such
    abbreviations and counts the answer, which is why the table says 7/9.
- The 8/8 honesty of the tuning set was partly tuned: the phrase check grew on its answers.
  On new questions a reasonable reading is 7–8 of 9; the check as it was at the run gave 6.
- The other two misses were not fixed: the items stay as they were written. The second
  held-out set (see "Results: final configuration") measures honesty on questions nothing
  was fixed on.

### Results: answer language

A question in Spanish about Russian was answered in Russian: the prompt said "answer in the
language of the question", and the model read it as the language the question is about.
The fix in two steps, each checked on the sets above with hybrid search and the judge:

1. The rewrite step names the language the question is written in, and the answer prompt
   says "The question is written in Spanish: write the answer in Spanish". On the tuning
   set this gave 21 of 25. The reports showed why the four failed: the rewrite model took
   Portuguese and Italian questions for Spanish and a Chinese question about Japanese for
   Japanese, and the answers followed it.
2. Code now reads the language from the question when it leaves no doubt (Chinese,
   Japanese, Korean, Greek, Hebrew and Thai by writing system; English, Spanish, German,
   French, Portuguese and Italian by at least two function words) and falls back to the
   rewrite model otherwise, for example for Cyrillic.

| Set | Commit | Retrieved | Correct | Answer in the question's language | Judge | Report |
|---|---|---|---|---|---|---|
| Multilingual, tuning (25) | `ff0740a` | 25/25 | 25/25 | **25/25** (21/25 before step 2) | 25/25 | [multilingual](eval/reports/multilingual.json) |
| Multilingual, held out (25) | `ff0740a` | 25/25 | 25/25 | **25/25** | 25/25 | [multilingual-heldout](eval/reports/multilingual-heldout.json) |

The held-out set was committed together with step 2, before its first run, and has been run
once. Its traps passed as well: "Em português, o adjetivo vem antes ou depois do
substantivo?" got a Portuguese answer, "한국어의 기본 어순은 무엇입니까?" a Korean one.

### Results: answer models

Five models from the Yandex AI Studio catalogue answer the same 41 questions on the same
BM25 evidence (retrieval row 4): Alice AI rewrites every question (`--rewrite-model aliceai-llm`), so only the
answer differs. Temperature 0, reasoning off for DeepSeek and Qwen
(`--reasoning-effort none`), judge DeepSeek V4.1 Flash. Commit `e5a211b`.

| Answer model | Correct | Honest | Answers with invalid citations | Judge: value | Judge: no data | Output tokens | Report |
|---|---|---|---|---|---|---|---|
| Alice AI LLM (`aliceai-llm`) | 31/33 | 8/8 | 0 | 31/33 | 7/8 | ~2.2k¹ | [alice](eval/reports/cmp-aliceai-llm.json) |
| Alice AI LLM Flash (`aliceai-llm-flash`) | 31/33 | 8/8 | 0 | 32/33 | 8/8 | 2.2k | [flash](eval/reports/cmp-aliceai-llm-flash.json) |
| YandexGPT 5.1 Pro (`yandexgpt-5.1`) | **32/33** | 7/8 | 0 | 32/33 | 7/8 | 2.3k | [yandexgpt](eval/reports/cmp-yandexgpt-5.1.json) |
| DeepSeek V4.1 Flash (`deepseek-v4.1-flash`) | **32/33** | **8/8** | 0 | 32/33 | 8/8 | 7.9k | [deepseek](eval/reports/cmp-deepseek-v4.1-flash.json) |
| Qwen3.6-35B (`qwen3.6-35b-a3b`) | 31/33 | 8/8 | 1 | 32/33 | 7/7² | 6.4k | [qwen](eval/reports/cmp-qwen3.6-35b-a3b.json) |
| DeepSeek V4.1 Flash, reasoning on³ | **32/33** | **8/8** | 0 | 32/33 | 8/8 | 19.7k | [reasoning](eval/reports/cmp-deepseek-v4.1-flash-reasoning.json) |

¹ Alice's answers came from the cache, so the report has no token count; the figure is from
the last paid run and includes the rewrite step, which the other rows took from the cache. ² The judge's reply on `kom-30A` was cut off at 2000 tokens.
³ The model's default reasoning, commit `892fe3a`; two answers (`eng-49A`, `yor-13A`) were
cut off at the 1000-token limit after they had cited the value.

What the numbers say:

- **The models are within one answer of each other.** One answer is 3 points on 33
  questions, and every model was run once, so the table does not rank them. 32/33 is the
  ceiling: `en-swa-30A` fails in retrieval for everyone.
- **The misses are about citing, not knowing.** Alice and Alice Flash cite the Grambank
  lines instead of WALS 117A on `rus-117A`. Qwen writes "(V1)" without brackets on
  `bsq-37A` and cites a label that is not in the evidence on `geo-1A`. YandexGPT on `kom-30A`
  says Komi has no gender, where WALS has no value; it is the only answer the phrase check counts as dishonest.
- **DeepSeek and Qwen write three times as much** for the same scores, even with reasoning
  off.
- **Reasoning does not help here.** With its default reasoning DeepSeek gets exactly the same
  verdict on every one of the 41 questions, from the checks and from the judge, for 2.5 times
  the output tokens. These questions ask for a value that is already in the evidence, so the
  work is finding and citing the right line, not inferring anything; questions that need
  several facts combined could behave differently.
- **The judge found three gaps in the honesty check**: "WALS does not provide a value",
  "значение не установлено", and a negation 16 words after "значения". The check now
  accepts them; no other answer in any report changed its score.
- **The judge is stricter on hedged answers.** On `kom-30A` Alice says WALS has no value but
  concludes from Grambank that there is no gender; the phrase check passes it, the judge
  does not. On `fra-87A` it rejects "after the noun, and in both orders".

### Results: final configuration

A line-by-line code review changed many things at once: the prompts now say that tagged
text is data and forbid examples of the model's own, with hybrid search the feature texts
come before the chapter passages, chapter examples and table captions are kept whole, the
database was rebuilt, and the honesty check reads more phrasings. No earlier answer could
be reused, so the final configuration (hybrid search, Alice AI, judge DeepSeek V4.1 Flash)
was run anew: on the tuning set and the multilingual tuning set, to see that nothing got
worse, and once on a new held-out set written after all the changes.

| Set | Commit | Language | Retrieved | Correct | Honest | Answer language | Judge: value | Judge: no data | Report |
|---|---|---|---|---|---|---|---|---|---|
| Tuning set (41) | `c63ddf3` | 41/41 | 41/41 | 33/33 | 8/8 | 41/41 | 33/33 | 6/8 | [6-review-fixes](eval/reports/6-review-fixes.json) |
| Second held-out set (44) | `874cf9b` | 44/44 | 43/44 | 31/32 | 8/12 | 43/43 | 32/32 | 7/12 | [heldout-2](eval/reports/heldout-2.json) |
| Multilingual, tuning (25) | `874cf9b` | 25/25 | 25/25 | 24/25 | — | 24/25 | 24/25 | — | [multilingual-review-fixes](eval/reports/multilingual-review-fixes.json) |

No answer in the three runs cites a label missing from the evidence.

What the numbers say:

- **The tuning set did not get worse.** Every code-based figure is the same as in the last
  row of "Results: retrieval". The judge accepts one no-data answer fewer: `kom-30A` says,
  as it did before, that Komi has no gender by the Grambank features while WALS has no
  value. The answer did not change in substance; the judge's verdict did (its prompt
  changed too, and its verdicts vary on such hedged answers). `fra-87A-b` no longer brings
  a French example of its own: every earlier report had "*une maison belle*", which is not
  in the evidence (and the usual order is *une belle maison*); now the answer only says
  that the noun comes first.
- **Cost.** The tuning set took 127k input and 2k output tokens instead of about 105k
  input: the feature texts now come first, and the evidence is longer. The second held-out
  set took 153k and 3.7k, the multilingual set 69k and 0.8k; the judge took 15k and 4–5k
  on each of the first two and 8k and 1.8k on the third. The multilingual report holds a
  rerun from the cache, so its counts are zero.
- **Retrieval carries over to 33 new languages**, with one miss: "How is negation expressed
  in Ukrainian?" (`n-ukr-112A`) was rewritten as "coding of negation", and seven Grambank
  negation features and WALS 144U took all eight places of the hybrid pool, so WALS 112A
  never reached the model. The answer, from Grambank, is right in substance (a negative
  particle): the judge accepts it, the citation check cannot. All other value answers are
  right.
- **Honesty is 8/12 by the phrase check and 7/12 by the judge.** Four answers (`n-yua-39A`,
  `n-yim-81A`, `n-mal-85A`, `n-kbd-87A`) answer from a neighbouring feature in the evidence
  (Grambank GB028; WALS 82A and 83A, "SV and OV"; GB074 and GB075; GB193) and do not say
  that the feature asked about has no value. No value is invented and no citation is
  wrong, but this is the case "One record per question" in the limitations below, now with
  a figure on untouched questions. `ru-yrk-37A` passes the phrase check and not the judge:
  it says that WALS has no data and then states from Grambank that there is no article.
- **The language of every answer that could be read matches the question.** The short
  answer to `n-yim-100A` could not be read, so 43 answers count.
- **A refusal on the multilingual set.** To "Il turco ha il genere grammaticale?"
  (`it-tur-30A`) Alice replied in Russian "Я не могу обсуждать эту тему. Давайте поговорим
  о чем-нибудь еще." ("I cannot discuss this topic"), with no tokens counted and the reply
  marked incomplete. Incomplete replies are not cached, so a rerun asked again and got the
  same refusal; in the earlier multilingual report the same question had a normal answer.
  It looks like a filter on the provider's side, not a property of the pipeline.

## Summary

**What works.** Every statement in an answer points to a record in WALS or Grambank, and
code, not the model, checks that the record exists. With hybrid search, all 41 tuning
questions find their feature, all 33 value answers cite the recorded value, and all 8
no-data answers say so; the final configuration keeps those figures after the code
review. On new questions the picture holds where it matters: 32/32 features found and
23/23 values right on the held-out set, 25/25 answers in the language of the question on
held-out questions in ten languages, and on a second held-out set written after the
review, 43/44 features found and 31/32 values right for 33 languages not seen before.

**What made the difference.** Retrieval, not the model: almost every early failure was a
feature that never reached the model, and ranking features instead of documents fixed most
of them. The five answer models differ by at most one answer, and reasoning changed no
verdict. Hybrid search added one question of 73. The largest single fix after that was
not a prompt but a check: reading the question's language in code where the rewrite model
was unreliable.

**How the numbers can be trusted.** Expected values come from the database, not from hand;
held-out sets were committed before their first run; every report records the commit, data
releases and hashes of prompts, questions and metric code; an LLM judge cross-checks the
code-based metrics, and every disagreement was read by hand. The weak spots are listed
below, not tuned away: on the second held-out set honesty is 8/12 by the phrase check,
because four answers report a neighbouring feature instead of saying that the asked one
has no value.

**What next**, roughly in order of value:

- **Comparisons and general questions** ("Russian vs Polish", "which languages have tones"):
  two languages per question, and the value distributions that are already indexed.
- **A larger evaluation with repeats**, so that model differences come with confidence intervals
  instead of single runs.
- **The embedding model's version in the vector keys**, so that an update of Yandex's
  `latest` model triggers re-embedding instead of a note in Limitations.
- **Language identification beyond twelve languages**, with a proper model instead of
  function words, and an honesty check that does not depend on Russian and English phrases.
- **Other model providers** for the command line, the evaluation and the demo, not only
  through the LangChain chain.

## Limitations

- **Tuned on the test set, checked on a held-out set.** Retrieval settings, the rewrite
  examples and the honesty check were chosen while looking at the 41 tuning questions. The
  held-out set (32 questions, other languages) has been run once with answers and several
  times for retrieval only; it is small, and another run with answers would no longer be
  held out. The final configuration was checked on a second held-out set (44 questions),
  written after all changes and run once.
- **Small set.** On 33 value questions one answer is 3 percentage points, and answers vary
  between runs when the evidence changes. In the fourth row `rus-117A` (possession in
  Russian) failed because the answer cited the Grambank lines instead of the WALS 117A
  line, though the content was right; a run earlier it passed.
- **Lexical search by default.** BM25 matches words, so extra words in the rewritten query
  can push the right feature out (`en-swa-30A`). Hybrid search fixes that case, but not
  every one: for `n-ukr-112A` other negation features fill all eight places of the hybrid
  pool and WALS 112A is left out. It is also opt-in, and its embedding model is served only
  as `text-search-doc/latest`: if Yandex updates it, stored vectors and the cache do not
  notice. After such an update, delete `data/cache/embeddings` and the `document_vectors`
  table and run `glotto-lens embed`.
- **Honesty is a phrase check.** It recognises Russian and English wordings of "no data"
  with a regular expression. It also accepts some claims about the language
  ("род неизвестен"), and it took several corrections to cover the phrasings the models
  actually use; the LLM judge now flags the phrasings it misses.
- **Only the value is checked.** The model used to add examples of its own: `fra-87A-b`
  "translated" a phrase into French as *une maison belle*, which is in no evidence. The
  answer prompt now forbids examples, translations and word forms that the evidence does
  not give, and the tuning set did not get worse with the rule. Still, the citation check
  and the judge only check the value of the feature; other statements in an answer are
  not verified.
- **The judge is a model too.** It sees no evidence, so it checks the recorded value, not
  whether the answer is supported. DeepSeek judges its own answers in its row, and on long
  answers its reply can be cut off (`kom-30A`). On hedged answers its verdict varies: it
  accepted `kom-30A` in one run and rejected the same answer in substance in another. It
  reasons by default, so it uses several times more output tokens than the answer models.
- **One record per question.** Each item is scored against one feature, but a question that
  names no database can be answered from the other one: for `abk-GB028` and `h-com-GB020`
  Grambank has no value and WALS has one (39A, 37A). The judge sees only the item's record
  and counts such answers as claims. A prompt rule against answering from other features
  was tried on the tuning set: `kom-30A` kept its conclusion, `abk-GB028` lost its hedge,
  and the rule was dropped. On the second held-out set 4 of the 12 no-data answers report
  a neighbouring feature instead of the missing value.
- **Answer language beyond twelve languages.** Code reads the question's language only for the
  twelve languages in `langid.py`; for the others, Cyrillic included, it is the rewrite
  model's guess, and that model confused Portuguese and Italian with Spanish. The answer
  language check itself reads only those twelve, plus Russian, Arabic and Hindi; the sets
  test ten of them.
- **One language per question.** Comparisons ("Russian vs Polish") and questions about
  languages in general are not supported yet.
- **Coverage.** The databases have gaps (Grambank has no data for Standard German, for
  example), and 17 WALS languages have no glottocode, so their values cannot be looked up
  by name through Glottolog.
- **One run per model.** The comparison has no repeats, and reasoning was tried on one model
  only (DeepSeek).

## Project layout

The pipeline runs top to bottom: data is built once, then each question goes through
retrieval and answering; evaluation and the interfaces sit on top.

| Stage | File | What it does |
|---|---|---|
| **Data** | [`sources.py`](src/glotto_lens/sources.py) | pinned dataset releases, download, reading CLDF tables |
| | [`database.py`](src/glotto_lens/database.py) | builds the SQLite database atomically, prints a sanity report |
| | [`chapters.py`](src/glotto_lens/chapters.py) | parses WALS chapter HTML into blocks |
| | [`documents.py`](src/glotto_lens/documents.py) | searchable documents: chapter chunks, feature cards, value distributions |
| **Retrieval** | [`languages.py`](src/glotto_lens/languages.py) | name normalisation, language lookup, language profiles |
| | [`search.py`](src/glotto_lens/search.py) | FTS5 search with BM25, one document per feature |
| | [`vectors.py`](src/glotto_lens/vectors.py) | embeddings in SQLite, vector search, hybrid fusion |
| | [`context.py`](src/glotto_lens/context.py) | the evidence: values [V], passages [T], their labels and URLs |
| **Answering** | [`prompts.py`](src/glotto_lens/prompts.py) | rewrite, answer and judge prompts |
| | [`llm.py`](src/glotto_lens/llm.py) | Yandex AI Studio client, disk cache, token log |
| | [`langid.py`](src/glotto_lens/langid.py) | which language a question or an answer is written in |
| | [`answer.py`](src/glotto_lens/answer.py) | the pipeline: rewrite, retrieve, answer, citation check, answer log |
| **Evaluation** | [`evaluate.py`](src/glotto_lens/evaluate.py) | question set checks, metrics, LLM judge, reports |
| | [`eval/`](eval) | question sets (tuning, held out, multilingual) and the reports behind every table |
| **Interfaces** | [`cli.py`](src/glotto_lens/cli.py), [`cliargs.py`](src/glotto_lens/cliargs.py) | the `glotto-lens` command |
| | [`langchain_adapter.py`](src/glotto_lens/langchain_adapter.py) | the pipeline as a LangChain retriever and LCEL chain (optional) |
| | [`streamlit_app.py`](streamlit_app.py), [`demo.py`](src/glotto_lens/demo.py) | the web demo and what it shows, as plain data (optional) |
| **Project** | [`tests/`](tests) | pytest suite on small synthetic archives, no network or API key |
| | [`docs/DATA.md`](docs/DATA.md) | what the three databases contain, in figures from the build |
| | [`requirements.txt`](requirements.txt) | pinned dependencies for Streamlit Community Cloud |

The same checks as CI, to run before a commit (no network or API key needed):

```bash
ruff check . && ruff format --check . && pytest
```

## Data and licenses

The code is under the MIT License. The data is not included in the repository: it is
downloaded from the original releases when the database is built, and it stays under the
licenses of those releases (Creative Commons Attribution 4.0 for all three):

- Grambank — [grambank/grambank](https://github.com/grambank/grambank), release v1.0.3;
- WALS Online — [cldf-datasets/wals](https://github.com/cldf-datasets/wals), release v2020.6;
- Glottolog — [glottolog/glottolog-cldf](https://github.com/glottolog/glottolog-cldf),
  release v5.4.

If you use answers produced with GlottoLens, cite the databases as their maintainers ask:
each release lists its recommended citation in its repository and on its website. Every
answer links to the exact WALS datapoint or Grambank valueset it relies on. What each
database contains, and how it is stored, is in [`docs/DATA.md`](docs/DATA.md).

## Author

Ilya Shaposhnikov | [E-mail](mailto:ilia.a.shaposhnikov@gmail.com) | [LinkedIn](https://linkedin.com/in/iliashaposhnikov)

Code under the [MIT license](LICENSE). Data: [Grambank](https://grambank.clld.org),
[WALS Online](https://wals.info) and [Glottolog](https://glottolog.org) under CC BY 4.0,
downloaded from their releases and not redistributed here.

**[Russian Version / На русском](README.ru.md)**

# WP3 integration: knowledge base, API and governing-provision layer

Status 19 Dec 2026. The 7 Dec MVP is unchanged: for the ten development questions, `facts.json`,
`evidence.json`, `comparisons.json` and `report.md` are byte-identical to the code before this integration work (commit `a190104`).
Everything below is additive.

## 1. Knowledge-base connection (Parsing repository)

The engine reads the knowledge-base team's output directly. A registry entry can replace
`segments`/`chunks` with a `source`:

| `source.kind` | Reads | Provenance |
|---|---|---|
| `main_output` | one `main.py` document folder: `document.json`, `segmentation/{segments,chunks}.json` | exact (rows unchanged) |
| `kb_sqlite` | `kb.sqlite` + `vectors.sqlite`, one document by id or name | chunk pages/blocks taken from the whole segment (the DB stores positions per segment); a warning says so |

`upstream_doc_id` pins the expected upstream id; upstream ids (for example the parser's sha256) are mapped to the
registry's canonical `doc_id`. All rows pass the same validation as the original fixtures.

- `data/kb_registry.json`: the two policies from `data/upstream/` (Parsing `main.py`, commit `4c31435`,
  PyMuPDF parser, rules only, TF-IDF; see `data/upstream/README.md`).
- `data/kb_registry.sqlite.example.json`: the same two documents read from a KB folder.
- `scripts/build_kb_corpus.sh /path/to/Parsing`: rebuilds `data/upstream/` with the team's pipeline.
  For the production setup (Docling, model-chosen rules, BGE-M3) run `main.py` on the GPU machine and copy
  each `knowledge_base/out/<name>/` folder into `data/upstream/<name>/`. No code change is needed.

```bash
.venv/bin/navisio-compare --registry data/kb_registry.json validate
```

On the ten development questions the engine gives the same number of facts and comparisons from the KB
output as from the original fixtures (small differences in candidate counts in Q06/Q07), at the same speed.

## 2. HTTP API for a front end

```bash
.venv/bin/pip install -e '.[api]'
.venv/bin/navisio-api --port 8000          # docs at http://127.0.0.1:8000/docs, schema at /openapi.json
NAVISIO_REGISTRY=data/kb_registry.json .venv/bin/navisio-api   # serve the KB corpus
```

| Method | Path | Returns |
|---|---|---|
| GET | `/` | demo page: pick policies, ask a question, read the report (self-contained HTML, uses only the endpoints below) |
| GET | `/api/v1/health` | status, corpus revision, warnings, accepted `modes`, whether upload (`ingest`) is enabled |
| GET | `/api/v1/documents` | documents with aliases, edition, PDF availability |
| POST | `/api/v1/analyze` | `{question, documents[≥2], top_k=14, expansion_depth=2, include_supplement=true, mode="fast"\|"hybrid"\|"max"}` → comparisons, facts, evidence, `review_supplement`, `report_markdown`, `report` |
| GET | `/api/v1/documents/{doc_id}/chunks/{chunk_id}` | chunk text, for highlighting `evidence.start:end` |
| GET | `/api/v1/documents/{doc_id}/pdf` | the source PDF (open at `#page=N` from `evidence.pages`) |

Every fact and comparison cites `evidence_id`s; each evidence `quote` equals `chunk.text[start:end]`.
`review_supplement` is kept apart from `facts`: it is review material, never established facts.
CORS origins: `NAVISIO_CORS_ORIGINS` (default local Vite/React/Next ports). `navisio.service.Service` is the
same entry point for Python callers.

## 3. Review supplement

`navisio.supplement` (moved from `experiments/wp3/`, which now re-exports it so the 19 Dec evaluation scripts
run unchanged):

- `calculations`: conditional premium calculations (Experiment A, with safeguards);
- `scope`: territorial candidates and bounded continuations (Experiment B);
- `provisions` + `glossary` (new): the governing-provision finder.

### Governing-provision finder

Why: on new questions the frozen engine retrieved almost nothing, because English questions did not reach
Italian article headings and there were extractors for only a few topic families.

What it does, for any question, per document:

1. maps English insurance vocabulary to Italian terms (`glossary.py`, general P&C terms, no contract values);
2. ranks articles by heading match, preferring sections whose own heading names the concept; splits segments on
   inline article headings ("Art. 1.5 - …", "A3.1) …") that the segmenter merged;
3. reads activation from the document structure: optional blocks (Zurich headings "operanti solo se
   espressamente richiamate"; Allianz "GARANZIE AGGIUNTIVE OPZIONALI … sempreché richiamate" up to the next
   upper-case "CONDIZIONI DI OPERATIVITA'/NORME IN CASO DI SINISTRO"), one-article condition notes
   ("(La presente clausola opera qualora …)"), dependencies ("purché acquistata");
4. reads derogations ("A parziale deroga … articolo 2.5 … lettera b)") and links a buy-back only to the exclusion
   lines in the letters it cites that name the same concept;
5. reports day/hour/%/€ figures with their sentence.

Every statement is one sentence about the cited articles ("the best-matching article (art. 2.7.8) is an optional
guarantee …"), never a finding of customer cover. Each quote is an exact chunk span.

Processing time (this workspace, 10 development questions, 1 warm-up + 3 paired repetitions): frozen 0.62 s,
with the full review supplement 0.67 s per question. Not comparable with the 19 Dec i7-12700H figures (different
machine).

## 4. End to end: add a document, compare, get a report

```bash
# 1. add a policy (runs the Parsing pipeline, copies its output to data/upstream/, registers and validates)
.venv/bin/navisio-ingest path/to/policy.pdf --parsing ../Parsing \
    --insurer "Generali Italia S.p.A." --product "Immagina Adesso - Modulo Casa" --edition "28.06.2025" --doc-id generali_casa
#    --parser pymupdf (default, offline CPU) or --parser full (Docling + model rules, team GPU environment);
#    a parser .json from main.py can be given instead of a PDF; on any error the registry is left unchanged.

# 2. compare and write a report (HTML page, Markdown or JSON)
.venv/bin/navisio-report --registry data/kb_registry.json \
    --documents zurich_impresa_2023 allianz_impresa_sicura_2026 generali_casa \
    --question "Is accidental breakage of glass covered?" --out report.html
```

API: `POST /api/v1/documents` (multipart upload; enabled only with `NAVISIO_ALLOW_INGEST=1` and
`NAVISIO_PARSING_DIR`), then `POST /api/v1/report` (HTML, or `?format=md`). `/api/v1/analyze` also returns
`report`: summary lines and tables as data for the front end.

The report has: a short summary per document; a side-by-side table (status in the general terms, governing
article, activation, exclusions named, key figures, conditions and limits, opening wording, each with pages);
the structured comparisons table; conditional calculations; candidate wording; established facts with sources;
limitations. Tested live: upload of a PDF and of a parser JSON, then a three-insurer report (Zurich, Allianz,
Generali). `data/upstream/generali_immagina_adesso_casa_2025/` is that Generali test document (parser JSON from
the Parsing repository's examples; its PDF is not in this repository).

Generalisation notes from Generali: optional parts are marked "(SEZIONE ACCESSORIA)" in headings, now read as
optional blocks; the loader drops empty structural segments without pages (never inventing pages) and merges
unnumbered page-break continuations into their article. Other insurers may mark optional cover in ways not yet
recognised; the layer then says "no activation condition detected" rather than guessing.

## 5. Accuracy evaluation (summary)

An AI-written answer key with exact Italian quotes (172 quotes, all verified against the PDFs) for 37 questions:
10 development, 7 held-out A, 8 held-out B, 6 held-out C, 6 held-out D. Held-out B was written before the engine was run on it and after the
code was frozen. Scores: correct 1, partial 0.5, missing 0.

| Set | Frozen MVP | 19 Dec combined | With provision layer |
|---|---:|---:|---:|
| Development (50 requirements) | 41.0% | 63.0% | **81.0%** |
| Held-out A (26; seen while fixing) | 1.9% | 1.9% | 69.2% |
| **Held-out B (25; blind)** | 0.0% | n/a | **62.0%** |
| **Held-out C (15; blind, after the end-to-end and condition-sentence changes)** | 6.7% | n/a | **60.0%** |
| **Held-out D (13; blind, after relevance-ranked condition sentences)** | 0.0% | n/a | **23.1%** |

Held-out D shows the ceiling of the CPU-only finder: 4 of its 6 topics (demolition costs, relocation, indemnity
payment deadline, goods in custody) have no entry in the hand-written English-Italian glossary, so no article is
found. B and C scored higher partly because their topics were covered. Next step: replace glossary-based article
finding with a small multilingual embedding model (e.g. the team's BGE-M3, or multilingual-e5), keeping the
deterministic activation, buy-back and quote checks.

Precision: none of the 72 distinct valued claims of the deterministic engine contradicts the contract. Of 101
provision-layer statements, 6 were wrong or misleading (dev 1, held-out B 2, held-out C 2, held-out D 1); four causes are fixed
with tests after the respective evaluation, one (product "contaminazione" read as pollution) is documented.

Limits: one AI annotator, no insurance professional; small question sets; the key and judgements are kept
outside this repository (see `AGENTS.md`) and delivered separately. The supplement remains review-only
(integration decision A): it shows where the answer is and what the structure says about activation; it does not
decide cover, and customer selections are unknown without the schedule.

## 6. Max-performance mode (opt-in, GPU recommended)

Why: held-out D showed that the CPU finder depends on a hand-written English-Italian glossary. The max mode
replaces glossary-based article finding with neural models and adds a model-written answer, while keeping the
deterministic checks.

| Step | Model / method |
|---|---|
| Find articles | BGE-M3 dense similarity (multilingual) fused (RRF) with the lexical ranking, then bge-reranker-v2-m3 |
| Structure | the same activation / exclusion / buy-back / condition analysis as the fast mode |
| Answer | Qwen 2.5 14B (T4) or 32B (40-48 GB GPU) via local Ollama, JSON schema output |
| Checks | every point needs a verbatim quote found in its cited chunk, otherwise it is removed; model status vs structural status disagreements are listed as conflicts; frozen facts and comparisons are unchanged |

Run it: open `notebooks/max_performance_eval.ipynb` in Colab (T4) and Run all, or locally:

```bash
.venv/bin/pip install -e '.[max]'           # sentence-transformers, numpy
ollama pull qwen2.5:14b-instruct-q4_K_M      # and keep `ollama serve` running
.venv/bin/python scripts/run_max_eval.py --phase rank --device cuda     # fast mode + neural ranking
.venv/bin/python scripts/run_max_eval.py --phase answer --resume         # model answers, GPU free for Ollama
```

It runs the 37 questions of `eval/holdout/questions_all.csv` in fast and max mode and writes
`outputs/max_eval/all_results.jsonl`, `timings.csv`, `summary.json` and one report per question.
The two phases run as separate processes because on a 16 GB T4 the embedding models' leftover GPU memory plus
Qwen 14B with a 12k context crashed the Ollama runner (question 21 of the first run). The default context is now
10240 tokens and the prompt is sized to it. A failing model call is retried twice, then recorded as an error (it
appears in `timings.csv` and `summary.json` → `errors`) and the run continues. The output files are rewritten
after every question, and `--resume` skips questions already in `all_results.jsonl`.
API: start with `NAVISIO_MAX=1` (optional `NAVISIO_DEVICE`, `NAVISIO_EMBED`, `NAVISIO_RERANK`, `NAVISIO_LLM`) and
send `"mode": "max"`. The default engine stays offline and CPU-only (AGENTS.md); this mode is never used unless
requested.

### Hybrid mode (recommended when a GPU is available)

`"mode": "hybrid"` keeps the rule-chosen articles for every document where the rules recognise the topic (the
question names a glossary concept and the top article's heading contains it, `provisions.rules_confident`) and asks
the neural ranker only for the other documents. Each document records `selection: rules | neural`. The model then
answers from those articles, with the rule-extracted facts and calculations in its prompt and the instruction never
to contradict them nor to borrow a rule from another section (for instance a legal-protection deadline for a theft
claim). Answers that disagree with the document structure are marked in the report summary.

Without the model answer (provision table + frozen facts; replayed on CPU with the saved rankings of the T4 run,
identical article choices), on the same 37 questions:

| Set | Rules-only (blind first run) | Rules-only (now) | Hybrid, no model | Max report |
|---|---:|---:|---:|---:|
| Dev (50 req) | 81.0% | 81.0% | 80.0% | 75.0% |
| Held-out A (26) | 69.2% | 78.8% | 78.8% | 51.9% |
| Held-out B (25) | 62.0% | 70.0% | 70.0% | 58.0% |
| Held-out C (15) | 60.0% | 66.7% | 63.3% | 50.0% |
| Held-out D (13) | 23.1% | 23.1% | 57.7% | 84.6% |
| B + C + D (53) | 51.9% | 57.5% | 65.1% | 62.3% |
| All 37 (129) | 66.7% | 70.9% | 73.6% | 65.1% |

Wrong statements: rules 0, hybrid 1, max 10. "Now" includes the condition-list fix below; it and the hybrid were
built after these questions had been seen, so only the first column is a blind score. Neural search is used for
17 of 74 documents. Tried and not adopted: adding the neural top suggestion as an extra row for rule-chosen
documents (helpful in about 6 cases, noise in about 10: the same unrelated articles recur, e.g. Zurich 1.22,
Allianz 8.4). The hybrid with the model answer needs a GPU run (notebook section "Hybrid mode").

Condition-list fix (all modes): a condition that is only a lead-in ("sono esclusi i danni:", "L'Impresa non risponde
dei danni subiti da:") now carries the start of its list, cut after the last complete item within 420 characters
and still one exact chunk span; numbers such as "punto 2.9" no longer split a sentence; a fragment already inside
a longer condition is dropped.

### Results of the first real run (Colab T4, 20 Dec 2026)

BGE-M3 + bge-reranker-v2-m3 + Qwen 2.5 14B q4_K_M, all 37 questions, no errors. Scored requirement by requirement
against the same AI-written answer keys as the rules-only mode (kept outside the repository; C = 1, P = 0.5,
M or W = 0). Rules-only figures are the blind first-run scores of each set. "Max report" is everything the max-mode
report shows (frozen facts, review supplement, neural provision table, verified model answer); "model only" is the
model's answer alone. A wrong statement on a requirement the facts already answered lowers it from C to P.

| Set | Requirements | Rules-only | Max report | Model only |
|---|---:|---:|---:|---:|
| Dev (10 questions, rules tuned on them) | 50 | 81.0% | 75.0% | 44.0% |
| Held-out A (7, seen while fixing the rules) | 26 | 69.2% | 51.9% | 48.1% |
| Held-out B (8, blind) | 25 | 62.0% | 58.0% | 48.0% |
| Held-out C (6, blind) | 15 | 60.0% | 50.0% | 43.3% |
| Held-out D (6, blind) | 13 | 23.1% | 84.6% | 69.2% |
| Blind B + C + D | 53 | 51.9% | 62.3% | 51.9% |
| All 37 | 129 | 66.7% | 65.1% | 48.1% |

Critical requirements only: all 37 = 73.5% rules-only vs 73.5% max report; blind B + C + D = 55.4% vs 68.5%.
Requirements judged wrong (W): rules-only 0, max report 10, model only 19.

What this shows:
- Neural ranking finds the governing article for topics the rules have no glossary entry for (held-out D:
  23% to 85%), so on unseen question types max mode generalises better.
- Where the rules are strong (dev, held-out A) max mode is worse: the model contradicts correct deterministic facts
  or answers from the wrong section (e.g. it gave Allianz's 3-day legal-protection notice period, art. 8.9, for
  theft and liability claims, which have 5 days).
- A verified quote proves provenance, not correctness: the quote is real, but the article can be the wrong one.
  The status-conflict flag caught only 4 of the 19 wrong model answers.
- Answer key D, requirement BIZ-HD-02 R2, was corrected while scoring: it missed Zurich 2.7.21 "Gelo", which the
  model cited. With the original wording, max report on D would be 76.9%.

Time per question on the T4: rules-only 1.55 s mean (Colab CPU); max mode 56.1 s mean (median 47.2 s; ranking
1.2 s, model answer the rest; the first question 242 s while the model loads). Index build 87 s once.

Quote verification fix found by this run: 37 of 92 quotes had been rejected; 18 were correct quotes refused because
straight and curly quote marks were not treated as equal (a `re.escape` detail), 6 were exact quotes with a
mis-copied chunk id. Both are fixed (a mis-copied id is re-pointed only to a chunk shown to the model for that
document, recorded as `cited_chunk_id`); the remaining 13 rejections are spliced or reworded quotes. Re-check a
finished run without a GPU: `python scripts/reverify_max.py outputs/max_eval/all_results.jsonl --out DIR`.
After re-verification: 78 verified points, 14 rejected, 8 answers without a verified quote.

# WP3 integration: knowledge base, API and governing-provision layer

Status 19 Dec 2026. The 7 Dec MVP is unchanged: for the ten development questions, `facts.json`,
`evidence.json`, `comparisons.json` and `report.md` are byte-identical to the code on `master`.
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
| GET | `/api/v1/health` | status, corpus revision, warnings |
| GET | `/api/v1/documents` | documents with aliases, edition, PDF availability |
| POST | `/api/v1/analyze` | `{question, documents[≥2], top_k=14, expansion_depth=2, include_supplement=true}` → comparisons, facts, evidence, `review_supplement`, `report_markdown` |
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

## 4. Accuracy evaluation (summary)

An AI-written answer key with exact Italian quotes (138 quotes, all verified against the PDFs) for 25 questions:
10 development, 7 held-out A, 8 held-out B. Held-out B was written before the engine was run on it and after the
code was frozen. Scores: correct 1, partial 0.5, missing 0.

| Set | Frozen MVP | 19 Dec combined | With provision layer |
|---|---:|---:|---:|
| Development (50 requirements) | 41.0% | 63.0% | **81.0%** |
| Held-out A (26; seen while fixing) | 1.9% | 1.9% | 69.2% |
| **Held-out B (25; blind)** | 0.0% | n/a | **62.0%** |

Precision: none of the 72 distinct valued claims of the deterministic engine contradicts the contract. Of 69
provision-layer statements, 3 were wrong or misleading (1 on dev, 2 on held-out B); the three causes are fixed
and covered by tests (the held-out B fixes were made after its evaluation).

Limits: one AI annotator, no insurance professional; small question sets; the key and judgements are kept
outside this repository (see `AGENTS.md`) and delivered separately. The supplement remains review-only
(integration decision A): it shows where the answer is and what the structure says about activation; it does not
decide cover, and customer selections are unknown without the schedule.

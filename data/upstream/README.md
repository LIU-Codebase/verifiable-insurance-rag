# Knowledge-base pipeline outputs

Produced by the knowledge-base team's pipeline (`LIU-Codebase/Parsing`, commit `4c31435`, 10 Dec 2026)
from `data/policies/*.pdf` with `scripts/build_kb_corpus.sh`:

- step 01: `navisio_parsing parse --parser pymupdf --carrier <zurich|allianz>` (rules only, no model);
- steps 02-04: `main.py --embed-model tfidf --no-label-model`.

Each folder is one `main.py` document folder (`document.json`, `segmentation/segments.json`,
`segmentation/chunks.json`, `segmentation/report.json`), read unchanged through `data/kb_registry.json`.

| Document | Segments | Chunks | Segmentation state |
|---|---:|---:|---|
| zurich_impresa_2023 | 604 | 698 | safe (product profile `zurich_impresa.yaml`) |
| allianz_impresa_sicura_2026 | 460 | 549 | safe (profile inferred from the document) |

The original fixtures in `data/fixtures/` (WP2 outputs, used by the frozen 7 Dec MVP) are unchanged.
The team's production run uses Docling and model-chosen rules; its folders can replace these
without code changes.

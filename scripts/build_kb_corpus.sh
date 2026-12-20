#!/usr/bin/env bash
# Rebuild data/upstream/ from the two policy PDFs with the knowledge-base team's pipeline
# (github.com/LIU-Codebase/Parsing, main.py: parsing -> segmentation -> embeddings -> KB).
#
#   scripts/build_kb_corpus.sh /path/to/Parsing [extra main.py options]
#
# Default: PyMuPDF parser with rules only, TF-IDF vectors, no model (runs on CPU, offline).
# For the team's production setup (Docling + model-chosen rules + BGE-M3), parse the PDFs
# with `main.py` on the GPU machine instead and copy each `knowledge_base/out/<name>/`
# folder to data/upstream/<name>/ (document.json + segmentation/).
set -euo pipefail
PARSING=${1:?usage: $0 /path/to/Parsing [main.py options]}; shift || true
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PARSING_PY:-$PARSING/.venv/bin/python}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/in"
declare -A CARRIER=([zurich_impresa_2023]=zurich [allianz_impresa_sicura_2026]=allianz)
for name in "${!CARRIER[@]}"; do
  PYTHONPATH="$PARSING/parsing" "$PY" -m navisio_parsing parse "$ROOT/data/policies/$name.pdf" \
    --parser pymupdf --carrier "${CARRIER[$name]}" -o "$WORK/in/$name.json"
done
(cd "$PARSING" && "$PY" main.py "$WORK/in" --embed-model tfidf --no-label-model \
   -o "$WORK/out" --db "$WORK/db" "$@")
for name in "${!CARRIER[@]}"; do
  dest="$ROOT/data/upstream/$name"
  rm -rf "$dest"; mkdir -p "$dest/segmentation"
  cp "$WORK/out/$name/document.json" "$dest/"
  cp "$WORK/out/$name/segmentation/"{segments.json,chunks.json,report.json} "$dest/segmentation/"
done
echo "Rebuilt data/upstream from Parsing@$(git -C "$PARSING" rev-parse --short HEAD)."
echo "Check: .venv/bin/navisio-compare --registry data/kb_registry.json validate"

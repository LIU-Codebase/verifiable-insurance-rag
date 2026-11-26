# Upstream team data contracts and decisions

## Parser (reference only)
Team parser emits versioned JSON with top-level `schema_version`, `doc_id`, `parser`, `pages`, `blocks`, optionally `carrier`, `mode`, `report`; block-level `id`, `type`, `text`, and `prov` [{`page`, `bbox`}]. It normalizes text and identifies heading hints; it does **not** segment clauses. Do not depend on parser internals for the comparison MVP.

## Segmentation (actual inputs in data/fixtures)
Source: `segmentation-main.zip` paired outputs under `results/`. These are the **same-version paired** chunks and logical segments: every `logical_segment_id` resolves to a segment `id` (checked for all files).

- `zurich_chunks.json`: 772 chunks; `zurich_segments.json`: 673 segments; `doc_id` = `zurich_impresa_cga`.
- `allianz_chunks.json`: 480 chunks; `allianz_segments.json`: 389 segments; `doc_id` = `allianz_impresa_sicura_2026`.

A chunk example contains `chunk_id`, `logical_segment_id`, `doc_id`, `type`, `heading_path`, `text`, `pages`, `source_block_ids`, `oversized_table`.
A logical segment includes `id`, `type`, `role`, `section_index`, `level`, `parent`, `number`, `label`, `text`, `pages`, `page`, `page_end`, `bbox`, `source_block_ids`, `provenance`, `values`, `parser_flags`, `retrieval_text`, among other keys. Some fields can be absent or empty; do not assert all always exist. `provenance` identifies original parser block/page/bbox. Parent-level provenance is **not** automatically precise for subchunk text offsets. Preserve physical PDF page numbers (1-based) and warn if exact localized provenance is not available.

Note: old `profiles/allianz.yaml` from segmentation is for a **different product** (Enterprise Property All Risks 2025), not Allianz Impresa Sicura 2026. The modern profile `profiles/allianz_impresa_sicura_2026_parsed.yaml` applies to these fixtures. Do not confuse editions.

## Embedding team's evidence
The classification team studied 11 clause topic labels: Coverage, Extensions, Exclusions, Limits_Deductibles, Definitions, Duration_cancellation, Claims, Obligations, Premium, Territory, Other. Their nearest-centroid models did not demonstrate clear, consistent superiority over CPU-friendly TF-IDF across tested documents. Use lexical retrieval first; make semantic retrieval a replaceable plug-in with a measured gain requirement. Classification labels are **not** evidence of contract semantics on their own.

## Documents
Zurich Impresa (Versione Rischi Nominati), 03/2023; Allianz Impresa Sicura, Ed. 452 - 04/07/2026. Physical page numbers in the segments must be compared with the PDF physical page, which might differ from the page numbers printed in contract sections.

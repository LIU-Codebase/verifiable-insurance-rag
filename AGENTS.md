# Agent rules for this repository
- This workspace implements ONLY the downstream comparison engine. Reuse and validate existing segmentation JSON; do not rewrite upstream parser or segmentation modules.
- Real source files are Italian legal/insurance documents. NEVER invent clauses, pages, limits, percentages, or coverage terms.
- Each evidence reference must resolve to an existing chunk/segment; quotes match source text exactly. Distinguish provenance verification from semantic entailment.
- Never imply an optional guarantee applies without verifying activation; a general Set Informativo does not contain the customer's policy schedule.
- Preserve RCT vs RCP and other contractual section boundaries.
- Ten benchmark questions are development examples, not a blind test; do not hard-code answers or read an answer key into the generator.
- Default workflow is offline and CPU-friendly. Do not require API credentials, Colab or downloading large models.
- Work incrementally, run tests, keep a clear status log and state limitations honestly.
- No credentials, `.env`, cookies or browser profile files in commits.

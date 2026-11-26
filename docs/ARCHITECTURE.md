# Architecture and status

**Boundary:** the team already developed PDF parsing and profile-driven segmentation. The comparison engine starts with their structured knowledge-base output, not raw PDFs.

```text
selected policy IDs + question
        |
query topic/section understanding
        |
retrieval across per-document segmented clauses
        |
parent/neighbor/cross-reference expansion; exceptions, exclusions, optional conditions
        |
clause/section alignment (RCT != RCP; fire != theft)
        |
structured fact extraction (rule/demo or optional LLM)
        |
deterministic numeric computation + fact-by-fact comparison
        |
provenance + semantic-support status (not conflated)
        |
structured JSON / evidence ledger / Markdown / audit flags
```

Earlier bounded pilot used three predefined topics and curated passages, with 17/17 exact-source evidence cards. That did **not** establish general autonomous retrieval or semantic support verification. The 10-question Navisio baseline is a *development* set: 10 UI runs, mean ~122.5 s UI timing, 38.5/40 selected fact-coverage (preliminary—not accuracy) and targeted audit 11 supported, 2 qualified among 13 selected additional claims. It does not prove overall superiority of either system.

**Design requirements:** strict document/edition scope, source references, cross-clause condition tracing, no unsupported blanket exclusions, schedule-dependent values left unknown, testable numeric logic, safe partial answers if no model configured. Use real paired fixtures here as inputs; allow easy swap to teammate updated outputs.

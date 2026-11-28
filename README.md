# Navisio comparison engine

The engine retrieves contractual passages, extracts evidence-bound facts and compares matching product terms from two or more registered insurance documents. It runs locally on Python 3.11+ using the standard library at runtime.

## Run the Zurich and Allianz example

From the project root, create the environment and install the package. The initial installation needs access to the packages or a local wheelhouse. Validation, retrieval, comparison and testing then run offline.

```bash
python3 -m venv .venv
.venv/bin/pip install 'pytest>=8,<10' 'setuptools>=68,<82' 'wheel>=0.42,<1'
.venv/bin/pip install --no-build-isolation -e '.[test]'
.venv/bin/python -m pytest -q
.venv/bin/navisio-compare validate

.venv/bin/navisio-compare retrieve --question 'denuncia di furto' \
  --documents zurich_impresa_cga allianz_impresa_sicura_2026 --top-k 2

.venv/bin/navisio-compare compare \
  --question 'Compare the basic fire/property-damage coverage approach in Zurich Impresa and Allianz Impresa Sicura. Does the label “All Risks” mean every event is insured?' \
  --documents zurich_impresa_cga allianz_impresa_sicura_2026 \
  --top-k 14 --expansion-depth 2 --out outputs/phase2b3/BIZ-DEV-01
```

BIZ-DEV-01 uses the Zurich policy alias `zurich_impresa_2023`. The command selects the corresponding 03/2023 edition using its manifest ID `zurich_impresa_cga`. The batch command resolves CSV aliases through the manifest. The single-question commands accept canonical registry IDs.

## Run the Phase 2C development benchmark

```bash
.venv/bin/navisio-compare batch --questions eval/dev/questions_only.csv \
  --top-k 14 --expansion-depth 2 --out outputs/phase2c
```

The command reads the questions in CSV order and uses the same engine and exporters as `compare`. Each question folder contains the five comparison artifacts plus `assessment.json`. The latter identifies the requested facets, matching comparisons, candidate facts, candidate passages, missing capabilities and review status. Read the [summary table](outputs/phase2c/benchmark_summary.md) or import the [summary CSV](outputs/phase2c/benchmark_summary.csv).

The evaluation-only [intent rubric](eval/dev/coverage_intents.json) describes what each question asks. It contains section and concept names, lexical cues and diagnostic categories. It contains no expected contractual values or comparison outcomes. Only the evaluator reads it. A conclusive, two-sided comparison must match the requested section, guarantee and concept for each facet to count as supported. The all-risks question additionally requires exclusion references. A matching established fact can count as partial support. Retrieved wording alone can identify an extraction gap. Cue-based gap diagnoses require review and apply to the retrieved passages only.

The runner looks for `coverage_intents.json` beside the CSV. Use `--intents PATH` to choose another rubric. A new or rephrased question without an exact intent entry runs normally and receives `requires_review`. Update the facet mappings when adding new comparison types. Functional coverage measures the current output on development examples. Independent semantic entailment and generalization to other editions remain unevaluated.

A row error produces an error record and processing continues. Exit code 1 signals row errors after summary generation. Invalid shared inputs such as an unreadable CSV produce a CLI error. The CSV records per-question elapsed seconds including first-use indexing and export. Batch result ledgers use an empty timings object for reproducible serialization. Registry loading and final summary generation fall outside those per-question timings.

## Integration

Supply a version 1.0 manifest with `--registry PATH` before the subcommand. Fixture paths follow the existing registry convention and resolve relative to the parent of the registry's directory. Each fixture is a JSON array. See [the upstream contract](docs/UPSTREAM_FORMAT.md) for fields. IDs are scoped to the document. Structural errors identify the file and offending record. Missing block locations generate warnings. Empty segment text is valid for structural headings. Exported pages retain the upstream 1-based physical PDF numbering.

```python
from pathlib import Path
from navisio.adapter import load_registry
from navisio.engine import Engine

snapshot = load_registry(Path("data/document_registry.json"))
engine = Engine(snapshot)
result = engine.compare("denuncia di furto", list(snapshot.documents), k=3)
```

Treat the loaded corpus as a read-only snapshot. Its revision is a SHA-256 digest derived from the manifest bytes and each input file in manifest order. A long-lived engine builds each selected document’s inverted index on first use and reuses it for subsequent questions. Reload the registry and construct a fresh engine to pick up changes. Each CLI invocation starts fresh. Changing packaged terminology takes effect in a new process.

## Contract-aware retrieval

The deterministic planner expands English and Italian terms from `src/navisio/terms.json` and records its investigation targets in `query.investigations`. For a broad coverage question it looks for the governing coverage provision, insured events, exclusions and optional guarantees. More specific queries can request notification, deductibles, indemnity calculations and other checks. Inject a replacement using `Engine(snapshot, planner=...)` and the `QueryPlanner.plan(question, documents)` interface.

Within each selected document, the engine starts with BM25, prioritizes recognized section titles, and selects representative article headings for the investigations. It follows numbered references, looks up quoted terms in the glossary, and searches for exception wording that cites the selected article. Explicit references can cross sections in the same edition. Each evidence record explains its selection. Same-section links identify contextual passages whose applicability requires review.

`--top-k` caps **all** passages per document, including expansions. The default is 3. `--expansion-depth` defaults to 1, accepts 0–8, and counts hops from directly selected passages. Zero disables traversal while preserving independent heading searches. Cached indices belong to a loaded document snapshot. A visited set bounds circular references. Missing and ambiguous references are recorded for review. An article with a structural heading and no chunk of its own may resolve to its first indexed descendant. Review the rest of a split article separately.

Candidate rank reflects selection order. The numeric score is the underlying lexical score and may be zero for an explicitly linked passage. An alternative `Retriever.search(doc, query, k)` can replace selection, including the original `LexicalRetriever`.

## Reading the output

- `result.json` contains the question, interpreted terms, sections, ranked candidates, per-document review status, evidence, audit findings, limitations, fixture revision and timings.
- `evidence.json` contains the same evidence ledger and source checks. Resolve each candidate’s `evidence_id` within that run. The chunk has the authoritative quote text. Use `chunk.text[start:end]` with zero-based Python character offsets and an exclusive end. Page and block metadata describe the entire chunk. Use `logical_segment_id` to look up its logical source and parent.
- Evidence includes the edition, section, available article number, provisional roles, exact wording cues from the quote or heading, linked evidence IDs and retrieval reason. The ledger retains the full selected chunk. A cue about the policy schedule prompts review of the actual schedule.
- `report.md` presents the review table, original headings, passages, chunk IDs and physical pages. Inspect the full clause before interpreting a snippet.
- `retrieval_seconds` includes first-use indexing. The CLI’s `wall_seconds` includes registry loading through comparison, before output serialization.

`retrieve` writes JSON to stdout. `compare` writes five files to its output folder. Use a distinct folder per question/run when retaining results. A repeated run replaces those files. CLI input and validation errors exit with status 2.

## Deterministic product comparisons

`comparisons.json` contains the pairwise comparison items and a ledger of qualification relationships. Both arrays are also embedded in `result.json`. A comparison identifies its canonical section and guarantee, the product editions, governing fact IDs, exact source evidence and outstanding questions. The full run includes `facts.json`, `evidence.json` and `report.md`. Corpus validation, extraction, comparison and tests all run locally.

- `same` and `different` describe the named attribute only. Two products can have the same primary notice period and different obligations to notify other recipients.
- For guarantee activation, `conditional_difference` requires affirmative wording for automatic inclusion on one side and express activation of the same named guarantee on the other. Customer activation remains unknown.
- `not_comparable` covers mismatched or incomplete measurement terms. A notice period includes its start condition. Comparable nominal EUR limits require explicit matching currency, period, valuation, activation and deductible/excess terms.
- `insufficient_evidence` identifies a requested attribute lacking established facts. The top-level `product_facts_available` can coexist with this outcome when other product facts were extracted.
- A relationship records its source fact, target article and any referenced letter. For `letter_anchor`, `target_span` locates the visible target passage within the last cited chunk, using zero-based character offsets and an exclusive end. The target may continue in another chunk. Unresolved references and unmapped groups of optional guarantees retain their original wording. A relationship establishes the location referenced by a clause. Its effect on a customer's claim still requires interpretation.
- Rankings, facts and comparison IDs are deterministic for the same ordered selection and source revision. Reported execution times vary.

The three development demonstrations use identical settings of 14 passages per document and expansion depth two. Their findings and limitations are in the [implementation status](IMPLEMENTATION_STATUS.md).

## Business interruption and notice periods

In a recognized business-interruption section, the engine looks for governing grants, references to the underlying damage section, payment qualifications, measurement clauses, duration provisions and exclusions. An `interruption` record can carry the named section, purchase condition, measurement basis, formula text, expressions, parameters, limits and qualifications. Expense components stay separate from primary payment methods. Literal formula text and upstream mathematical notation retain their original order and sign. Inputs and customer-specific amounts remain unvalued.

A `deadline` record separates quantity, unit, day-count convention, alternative starting events, recipients identified in the passage and original conditions. An unspecified day-count convention stays unspecified. `same` can describe the **base** period even when a separately cited option modifies it. `conditional_difference` reports comparable nominal durations with different starting triggers. Authority reports are recorded separately. The result does not compute calendar dates.

Each comparison side carries the governing fact IDs and `qualification_fact_ids`. Follow the latter and `condition_evidence` for direct-payment exceptions, formula provisions and targeted notice extensions. A schedule-dependent extension can be associated across sections only within the same product edition and for an explicitly named article and subclause. The parser recognizes selected Italian drafting forms. Unparsed references remain in the original wording.

To reproduce the three development demonstrations from the project root:

```bash
.venv/bin/python - <<'PYTHON'
import csv
import subprocess
from pathlib import Path

with Path("eval/dev/questions_only.csv").open(encoding="utf-8-sig") as source:
    for row in csv.DictReader(source):
        if row["question_id"] in {"BIZ-DEV-01", "BIZ-DEV-02", "BIZ-DEV-03"}:
            subprocess.run([
                ".venv/bin/navisio-compare", "compare", "--question", row["question_en"],
                "--documents", "zurich_impresa_cga", "allianz_impresa_sicura_2026",
                "--top-k", "14", "--expansion-depth", "2",
                "--out", str(Path("outputs/phase2b3") / row["question_id"]),
            ], check=True)
PYTHON
```

## Structured facts

`facts.json` contains the fact ledger and potential conflicts. The same records are embedded in `result.json` as `contract_facts` and `potential_conflicts`. Each document lists its `contract_fact_ids` and `product_fact_status`. Legacy per-document `coverage`, `status`, and `facts` fields continue to describe the comparison stage. A run with established product wording reports `product_facts_available` even when the customer's schedule is missing.

Each fact identifies its edition, section, article, governing evidence and chunk pages. Resolve `wording` in the governing evidence's `wording_field` (quote or original heading path). Other evidence IDs distinguish supporting passages, related exclusions, derogations, and conditions. The engine validates all IDs against the source-verified ledger, checks scope, and reruns the wording rule before accepting an established interpretation. IDs are deterministic for the same source, wording and rule concept.

- `review_status=established` describes a narrow product-text finding under a documented rule. `interpretation=rule_inference` identifies normalized coverage-basis readings. Semantic verification remains `not_checked`.
- `applicability=contractual_condition` records a condition, such as express activation. `schedule_required` records a parameter referred to the schedule, with no invented value. `customer_applicability=unknown` identifies the outstanding customer question.
- The bounded rules cover enumerated insured events, coverage grants, exclusion provisions, express derogations, optional activation and schedule references. Unrecognized passages stay available in the evidence ledger. A missing or ambiguous event list can leave a proposed basis under review.
- Standalone EUR limit statements with an explicit subject and period can trigger a potential conflict within the same document edition and section. Conflicting facts retain both source values and require review. Numeric extraction excludes examples and optional or derogating headings. Clause-level exclusion and exception links preserve qualification context. They do not decide the outcome of a claim.

`provenance_verified` records an exact match in the indexed upstream JSON. A zero-hit document has status `insufficient_evidence`. See the [implementation status and test log](IMPLEMENTATION_STATUS.md).

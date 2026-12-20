# Navisio comparison engine

**19 Dec 2026:** knowledge-base connection, HTTP API for a front end and the governing-provision review layer are described in [docs/WP3_INTEGRATION.md](docs/WP3_INTEGRATION.md).

For the December 7 offline demonstration, open the [frozen comparison and replay guide](docs/FINAL_GPU_EVALUATION.md).

The current LLM checkpoint uses a local Ollama GGUF server on Colab or a workstation. See the [Phase A runbook](experiments/colab/phase_a.md) for the gated pilot and import commands.

The engine retrieves contractual passages, extracts evidence-bound facts and compares matching product terms from two or more registered insurance documents. The default contract-aware lexical mode runs locally on Python 3.11+ using the standard library. Optional hybrid retrieval adds a multilingual CPU encoder.

## Complete comparison and claim review

From the repository root, run an offline comparison into a fresh output directory:

```bash
.venv/bin/navisio-compare analyze \
  --documents zurich_impresa_cga allianz_impresa_sicura_2026 \
  --question "Compare suspension for unpaid subsequent instalments and any optional extension." \
  --top-k 14 --expansion-depth 2 --extraction deterministic --verification rules \
  --out outputs/my-premium-comparison
```

The six artifacts are `result.json`, `evidence.json`, `facts.json`, `comparisons.json`, `verification.json` and `report.md`. To enable local inference, use `--extraction assisted --backend ollama --verification ollama --max-tokens 768`. Each proposal retains its own span-bound wording, amount and source references. Rules remain available on inference failure. The separate verifier considers other retrieved passages from the same product and edition, including references to governing article groups. Rule findings, model judgments, disagreements and unresolved claims remain visible. Review statuses apply to the supplied evidence; none constitutes independent human approval.

To reproduce the ten-question development run, six synthetic diagnostics and reanalysis of the original GPU replies into a fresh directory:

```bash
.venv/bin/python eval/extraction/evaluate_mvp.py \
  --out outputs/mvp/reproduction --pilot-journal outputs/checkpoint-b/ollama-election-v2.json
```

The saved [Zurich–Allianz comparison](outputs/mvp/delivery/BIZ-DEV-04/report.md) includes the Allianz proposal's null value, the rule-extracted **15 to 30 days**, and the separate schedule requirement. The [evaluation summary](outputs/mvp/delivery/summary.md) and [GPU claim review](outputs/mvp/delivery/gpu-replay/report.md) separate functional coverage, structural acceptance and machine-assessed omissions. The [Colab runbook](experiments/colab/phase_a.md) describes the controlled follow-up on identical evidence.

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

## Premium clauses

Questions about missed premium payments and instalment pricing use the same offline CLI and evidence ledger. For example, run:

```bash
.venv/bin/navisio-compare compare --question 'What loading applies if I pay the premium quarterly?' \
  --documents zurich_impresa_cga allianz_impresa_sicura_2026 --out outputs/premium-example
```

In `facts.json`, a suspension fact records the stated day count, clock hour, starting event, available resumption wording and frequency qualification under `premium`. An extension records the original and amended duration. Its activation references identify the retrieved schedule condition. An extension whose group condition cannot be resolved requires review. Pricing facts identify the payment frequency and its quoted percentage. Missing prices remain unknown. The original heading, article, pages and quote identify whether the term came from the conditions or an information-set summary.

Run `.venv/bin/navisio-compare batch --out outputs/premium-milestone` to reproduce the development run. Inspect the [missed-payment report](outputs/premium-milestone/BIZ-DEV-04/report.md) and [instalment-pricing report](outputs/premium-milestone/BIZ-DEV-05/report.md). Customer-specific day counts and monetary calculations remain pending.

## Phase 3A hybrid retrieval

The planner still produces the question, recognized sections and investigation targets. Within each selected document, BM25 ranks the existing chunks. The optional vector index embeds each heading path and original chunk text and ranks cosine similarity to the original question. Known query sections restrict semantic candidates before fusion. Weighted reciprocal-rank fusion combines BM25 and the highest-ranked positive-similarity candidates. The existing contract retriever then selects structural anchors and expands explicit references, definitions and possible exceptions within the same edition and passage budget. Article numbers, source offsets and quotes still come from the segmentation JSON. Evidence records show contributing ranks for fused candidates. Semantic similarity is a retrieval signal; semantic verification remains pending.

### Reproduce the CPU experiment

From the repository root, use the existing virtual environment. The following downloads the pinned model once. CLI retrieval and unit tests never download weights.

```bash
.venv/bin/python -m pip install 'numpy==2.5.5' 'onnxruntime==1.32.0' 'tokenizers==0.23.3'
model_dir=.cache/minilm
model_base=https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/2c4055b12046f11709e9df2c122e59ffbdc2f900
mkdir -p "$model_dir"
curl -fLsS "$model_base/tokenizer.json" -o "$model_dir/tokenizer.json"
curl -fLsS "$model_base/onnx/model_quantized.onnx" -o "$model_dir/model.onnx"

.venv/bin/python eval/retrieval/run.py --model "$model_dir" --out outputs/phase3a-reproduction
NAVISIO_TEST_MODEL="$model_dir" .venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

The paired runner requires a **new output directory**. It runs all ten questions in two fresh processes, checks for fallback, and writes both sets of standard artifacts, per-product retrieval metrics and a configuration manifest with weight hashes, package versions, wall time and peak RSS on Linux with GNU time. The evaluation-only CSV lists selected source chunk IDs for each question and product. It is read after retrieval. Its 38 positive judgments are a non-exhaustive development sample. Inspect both found IDs and missed targets when reviewing a change. [Experiment results](outputs/phase3a/final/retrieval_quality.csv) · [Measured configuration](outputs/phase3a/final/configuration.json)

### Configure retrieval

- The optional `semantic` extra installs NumPy for pooling, ONNX Runtime for CPU inference and Hugging Face Tokenizers for local tokenization. Install it using `.venv/bin/python -m pip install --no-build-isolation -e '.[semantic]'` for compatible versions. The experiment above pins the versions measured on Python 3.12.
- Pass `--embedding-model PATH` to `retrieve`, `compare` or `batch` to enable hybrid mode. The tested model is the quantized multilingual MiniLM ONNX export, 384 dimensions, masked mean pooling, up to 128 tokens including the heading, batch size 8 and two ONNX intra-op CPU threads. The tokenizer and weights occupy about 130 MiB together. Only ranking input is truncated. The selected evidence retains the original chunk. [Pinned model files](https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/tree/2c4055b12046f11709e9df2c122e59ffbdc2f900)
- BM25 has weight 1. Set `--semantic-weight` to change the vector weight (default 1) and `--semantic-candidates` to change its candidate cutoff (default 64). Each contributing rank adds its weight divided by 60 plus the rank, i.e. `weight / (60 + rank)`. Optional `--diversify` prioritizes one candidate per logical segment before repeats. Structural anchors and explicit cross-references retain selection priority.
- Python callers can inject an `Embeddings` implementation into `VectorSearch`, a replacement `SemanticSearch` or `Reranker` into `HybridRanker`, and the resulting ranker into `ContractRetriever`. The packaged encoder expects a compatible token-level ONNX model and tokenizer. Indexes and query embeddings are cached in memory for the current process. A fresh process rebuilds them.
- Omit `--embedding-model` for the original retrieval mode. Missing optional dependencies, missing model files or inference failures select the lexical fallback and record the reason in each affected product's review notes. Ordinary `.venv/bin/python -m pytest -q` uses local fixtures and skips the optional real-encoder test.

## Phase 3B frozen-evidence extraction

Use `freeze` to convert an existing comparison result into an ordered extraction input. Supply the retrieval settings used to produce that result. The paired experiment imports these settings from the Phase 3A manifest and adds the selected retrieval mode. The input contains the question, selected editions, source snapshot revision, passages and retrieval metadata. Its SHA-256 digest includes passage and document order. On replay, the engine resolves every quote, source offset, physical page list, section, article and linked evidence ID against the supplied registry. A digest identifies the input; the registry supplies the underlying source text.

```bash
# From the repository root. Choose unused output paths.
printf '%s\n' '{"mode":"lexical","top_k":14,"expansion_depth":2}' > /tmp/navisio-lexical-config.json
.venv/bin/navisio-compare freeze \
  --result outputs/phase3a/final/lexical/BIZ-DEV-01/result.json \
  --config /tmp/navisio-lexical-config.json --out outputs/my-replay/input.json
.venv/bin/navisio-compare extract --input outputs/my-replay/input.json \
  --mode deterministic --out outputs/my-replay/baseline.json
```

`extract` supports `deterministic`, `llm` and `both`. Only the latter two contact a model. One request contains the question and the ordered evidence from one edition. There is no additional retrieval. The provider receives a strict JSON Schema and a system instruction to treat the passages as untrusted text. It can return explicit or inferred facts, scoped qualifications and dimension-specific abstentions. Concept names are extensible. Numeric and other proposed values must occur literally in the governing quotation. The engine assigns source metadata and stable IDs locally. A qualified exception may cite another section from the same edition and carry `scope: uncertain`.

In the output, `proposed` preserves parsed model proposals, `accepted` records structurally valid facts, and `rejected` identifies the exact proposal index and validation failure. `raw_response` also preserves incomplete responses when returned by the server. Every accepted proposal has `review_status: needs_review` and `semantic_verification: not_checked`. Disagreements group records by governing evidence and compare concept, wording and literal value. Neither source overlap nor identical core fields establishes equivalent contractual scope. Only deterministic facts feed the existing comparison commands.

### Run a local model and reproduce the evaluation

Use a local chat-completions server with JSON Schema support. This CPU experiment used llama.cpp build b6000 and Qwen2.5-0.5B-Instruct Q4_K_M. The Python client uses the standard library. The server and weights are optional for the framework and unit tests. The following setup reproduces the tested Linux x86-64 configuration.

```bash
mkdir -p .cache/phase3b
curl -fLsS https://github.com/ggml-org/llama.cpp/releases/download/b6000/llama-b6000-bin-ubuntu-x64.zip \
  -o .cache/phase3b/server.zip
unzip -qo .cache/phase3b/server.zip -d .cache/phase3b/runtime
curl -fLsS https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  -o .cache/phase3b/qwen.gguf
# Expected GGUF SHA-256: 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db
LD_LIBRARY_PATH=.cache/phase3b/runtime/build/bin .cache/phase3b/runtime/build/bin/llama-server \
  -m .cache/phase3b/qwen.gguf --alias navisio-local --host 127.0.0.1 --port 18087 -c 16384 -t 4
```

In another terminal, or with the experiment server already running:

```bash
.venv/bin/python eval/extraction/run.py \
  --phase3a outputs/phase3a/final --retrieval lexical --mode both \
  --model navisio-local --endpoint http://127.0.0.1:18087/v1/chat/completions \
  --temperature 0 --max-tokens 768 --timeout 120 --out outputs/phase3b-reproduction
NAVISIO_TEST_MODEL=.cache/minilm .venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

For a single case, pass the same provider flags to `navisio-compare extract --mode both`. For another local server, set `--endpoint` to its complete chat-completions URL and `--model` to its served model name. Remote inference requires explicit `--allow-external` and HTTPS. Supply credentials through `NAVISIO_LLM_API_KEY` only when the chosen server needs them. Provider errors, incomplete responses, and products with no input evidence have distinct statuses. The single-case CLI writes the diagnostic artifact and returns a nonzero code for failed or incomplete calls. A mock is used only by unit tests.

The evaluation runner requires a fresh directory. It replays four synthetic cases and all saved development question results for the selected Phase 3A mode. It records model settings, request hashes, prompt version hash, returned usage and provider wall time. A deterministic-only dry run uses `--mode deterministic`. After an interrupted scoring step, run `.venv/bin/python eval/extraction/diagnostics.py RUN_DIRECTORY` once all extraction files exist. The scorer reads saved outputs without repeating inference. Synthetic labels are provisional author annotations. The separate `eval/extraction/holdout/` cases are reserved and were excluded from tests, prompts and this evaluation. Independent review is still needed. [CPU experiment diagnostics](outputs/phase3b/cpu/diagnostics.json)

## Checkpoint A — batched model extraction

For experimental model extraction from a frozen input, use `extract --batched --mode both`. The command also runs the deterministic baseline on the identical input. Existing comparison and replay commands retain their defaults.

```bash
.venv/bin/navisio-compare extract --batched --mode both \
  --input outputs/phase3b/cpu/BIZ-DEV-04/input.json \
  --endpoint http://127.0.0.1:18087/v1/chat/completions --model navisio-local \
  --context-tokens 8192 --max-tokens 768 --timeout 120 --retries 1 \
  --out outputs/my-checkpoint-a/extraction.json

.venv/bin/python eval/extraction/batch_report.py \
  outputs/phase3b/cpu/BIZ-DEV-04/extraction.json \
  outputs/my-checkpoint-a/extraction.json --out outputs/my-checkpoint-a/summary.json
```

Set the context allowance to fit the served model. The packager reserves generation tokens, budgets the messages and JSON Schema, and includes a chat-template allowance. By default it estimates input size conservatively from UTF-8 bytes for byte-backed tokenizers. Pass `--tokenizer-json PATH` to count the serialized input with a matching local Hugging Face tokenizer (optional `tokenizers` package). The server's template can differ; each returned attempt records its actual usage when available.

Each target contains one provision from one edition and carries its existing retrieval concept labels. Oversized targets split at original line boundaries. Context candidates come from contiguous chunks, nearby pages within the section, and explicit links including links across sections. Context is prioritized within the budget; omitted candidates are listed. The model returns span IDs for facts, qualifications or abstentions. The client resolves those IDs against the frozen evidence and validates any proposed literal value. A bounded response can propose up to two facts per batch; a complete audit of the requests does not establish that every legal effect was extracted.

A schema or citation failure or truncated generation permits up to `--retries` corrective attempts (0–2). A transport failure or indivisible span exceeding the input allowance is recorded for review. Each completed batch is journaled next to the output under `extraction.json.batches/`. Choose a fresh output path. Inspect `attempts`, `omitted_context`, `unprocessed` and product status before using the merged ledger. A partial result is saved even when the CLI exits with code 1. A frozen input plus the journal preserves progress if the process is interrupted; replay uses a new destination. Accepted model facts continue to require semantic review.

On the measured two-product pilot, all 16 bounded calls returned complete JSON, but every proposed fact failed validation. Both product outputs are partial. Deterministic extraction remains the usable default. [Pilot measurements](outputs/checkpoint-a/summary.json)

For the five-case Qwen2.5-7B GPU pilot, see the [Checkpoint B Colab runbook](experiments/colab/README.md), [baseline comparison](experiments/colab/report.md) and [interpretation review worksheet](experiments/colab/review.md).

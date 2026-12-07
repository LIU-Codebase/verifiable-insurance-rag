# Phase A · Ollama GGUF inference

The pilot uses four short probes and the existing five bounded requests. It selects two Harbour provisions, two Archive provisions, and Allianz 1.11.5 from the frozen Zurich–Allianz premium pair. The real batch includes the ordinary payment provision and the schedule gate as context. It tests evidence binding on that endorsement. A two-insurer suspension conclusion requires additional evidence and review.

## Controlled rerun after the completed T4 evaluation

The original portable runner matched the local refined extractor and separate claim verifier byte for byte. Its review mode covered accepted claims only. The final notebook selects `--final-gpu`, which also runs five isolated verifier-only challenges after the extraction sequence. Their provisional expectations live in the local importer. The ten development questions run separately on CPU.

1. From the repository root rebuild the runner with `.venv/bin/python experiments/colab/checkpoint_b.py bundle-ollama`. Use the original `experiments/colab/checkpoint_b_input.zip`. The notebook checks the SHA-256 of both uploads.
2. Open [phase_a_ollama.ipynb](phase_a_ollama.ipynb) in local VS Code. Use the official Colab extension, **Select Kernel → Colab → New Colab Server**, and select a fresh **T4 GPU Python** runtime. Upload **ollama_pilot.pyz** and **checkpoint_b_input.zip** from `experiments/colab/` directly to `/content/` using **Upload to Colab**.
3. Execute **code cell 1** to mount private Drive, validate the uploads and check GPU allocation. Execute **code cell 2** to verify and unpack Ollama 0.13.5. Execute **code cell 3** once to start the loopback server, pull the pinned Q4_K_M model, run four smoke tests and check the matching model's GPU residency. The cell runs the five extraction requests, reviews each structurally accepted claim where its evidence fits and runs the five separate challenge reviews. It shuts down the server on exit. Allow enough disk space for the pinned distribution and weights.
4. Save the new `My Drive/NavisioScopeRerun/ollama-<id>.json` in your repository as `outputs/mvp/scope-rerun-journal.json`. On failure keep that journal and the matching `setup-<id>.log`. The journal checkpoints each call. Importing it is offline and does not retry failed calls.
5. From the repository root run the following into fresh output directories.

```bash
.venv/bin/python experiments/colab/checkpoint_b.py import-ollama \
  outputs/mvp/scope-rerun-journal.json --out outputs/mvp/scope-rerun
.venv/bin/python eval/extraction/evaluate_mvp.py \
  --pilot-journal outputs/mvp/scope-rerun-journal.json --out outputs/mvp/scope-comparison
diff -u outputs/mvp/final-gpu/report.md outputs/mvp/scope-rerun/report.md
```

The first command produces `extraction_results.json`, `verification_results.json`, `evaluation.json`, `model_runtime.json`, `report.md` and the raw/replayed `audit.json`. Compare the raw model status and combined status on each challenge. A missing verdict, a request mismatch or a rule-only assessment provides no model-verification result. The second command validates identical ordered passages before adding the Allianz result to `BIZ-DEV-04/report.md`. The source quotes, policy scope and deterministic fallback remain available there.

The December 5 baseline journal is `outputs/mvp/final-gpu-journal.json` (extraction revision 2). The rerun uses revision 3 and the same frozen requests, source IDs, structural schema, Ollama model and generation settings. Compare values, qualification roles and spans, missing information, and raw and combined verdicts by governing provision or challenge ID. A difference in reports gives `diff` exit code 1. See the [baseline findings and demonstration decision](../../docs/FINAL_GPU_EVALUATION.md).

The earlier December 2 journal completed five extraction calls. Correcting a whitespace false positive changed four accepted requests to five requests yielding five distinct source-bound facts. The prior output omitted the numerical Allianz extension and its structured Schedule gate, and left the explicit instrument deductible null. It had zero independent verifier requests. See the [earlier replay](../../outputs/mvp/delivery/gpu-replay/report.md). Both judgments in the new experiment use the same model. Independent human accuracy is unmeasured.

## Local validation

```bash
.venv/bin/python experiments/colab/checkpoint_b.py import-ollama \
  outputs/checkpoint-b/ollama-results.json \
  --out outputs/phase-a/ollama-review
```

Read `report.md` for the attempted/planned counts, structural/transport failures, rejected proposals and abstentions. In `audit.json`, the top-level `config` identifies the effective Ollama backend. The historical export settings are retained in `frozen_package_config`, and each call records its generation options. The importer recomputes the smoke checks from raw replies, checks the model identity, request, schema and input hashes, and reuses the existing exact-span and literal-value validators. It never schedules a retry or the full benchmark. Choose a fresh output directory for each import.

Use the [case worksheet](review.md) to review whether the accepted facts preserve the Harbour election, the Archive manuscript schedule, and the Allianz endorsement’s express schedule requirement. Record omitted qualifications and wrong property associations separately from transport, schema and source-binding failures. All-abstention output can be well-formed and leave the question unresolved. Phase A acceptance requires actual grounded real-policy facts with material qualifications retained or explicitly flagged. Independent human-reviewed accuracy remains unmeasured.

## Local Ollama execution

On a machine with Ollama and space for the [4.7 GB model](https://ollama.com/library/qwen2.5:7b-instruct-q4_K_M), start the service in one terminal:

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve
```

In another terminal, with the local virtual environment available:

```bash
OLLAMA_HOST=127.0.0.1:11434 ollama pull qwen2.5:7b-instruct-q4_K_M
.venv/bin/python -m navisio.ollama_pilot \
  --input experiments/colab/checkpoint_b_input.zip \
  --out outputs/checkpoint-b/ollama-results.json
```

The runner accepts `--model`, `--origin` and `--timeout`. The default tag is pinned to manifest `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`. Other installed local GGUF models are recorded under their own identity. The default experiment uses temperature 0, seed 0, an 8,192-token context, 96 output tokens per probe, 768 per extraction and a 180-second HTTP timeout. Each journal is written to a new file and checkpointed after each call.

For ordinary local replay of a single frozen input, choose `navisio-compare extract --backend ollama --mode both --batched --input … --out …`. This entry point also smoke-tests the model. If preflight fails, `both` writes deterministic extraction and the failure reason and exits with a nonzero status. The original chat provider and offline deterministic CLI remain available.

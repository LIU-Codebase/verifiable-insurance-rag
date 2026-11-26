# Navisio Comparison Engine — Codex starter

This is a **handoff pack**, not a completed framework. It contains real outputs from the upstream team, source PDFs and an implementation brief. Keep the implementation independent of the older Navisio UI/Playwright automation.

## Local setup (Ubuntu + VS Code + Codex)

```bash
mkdir -p ~/Downloads/Codes/navisio-comparison-engine
cd ~/Downloads/Codes/navisio-comparison-engine
unzip -o ~/Downloads/Navisio_Comparison_Engine_Starter.zip
cd navisio-comparison-engine
code .
```

In VS Code's Codex chat, paste:

> Read `CODEX_PROMPT.md`, `AGENTS.md`, and `docs/` first. Implement the comparison-engine MVP in this workspace, following the phases and acceptance criteria. Begin by validating the two real upstream JSON fixtures, then implement the offline retrieval/evidence/structured-comparison pipeline, tests, and CLI. Run the tests and demonstrate one dev question. Do not require Google Colab or paid APIs for the first version. Show files created, commands run, test results, and remaining limitations.

## What's here

- `CODEX_PROMPT.md`: full requirements and actionable acceptance criteria.
- `AGENTS.md`: guardrails for coding agents.
- `docs/ARCHITECTURE.md`: proposed dataflow and honest limitations.
- `docs/UPSTREAM_FORMAT.md`: details from the parser/segmentation/embedding team.
- `docs/REGRESSION_PRIORITIES.md`: domain edge cases discovered during benchmarking.
- `data/fixtures/{zurich,allianz}_{segments,chunks}.json`: REAL paired segmentation outputs for Zurich Impresa 03/2023 and Allianz Impresa Sicura 04/07/2026.
- `data/policies/*.pdf`: source documents, for citation spot-checks, not a replacement for upstream parsing.
- `data/document_registry.json`: fixture identity/edition mapping.
- `eval/dev/questions_only.csv`: the ten **development** questions. They are not blind test cases.

## Where to put other materials

- Put newer team-produced `segments.json` and `chunks.json` under `data/upstream/<document_id>/` when integration is ready; preserve their fields and update the registry. Avoid manually modifying provenance.
- Put experimental Colab notebooks under `experiments/colab/` **only if needed**. Colab runs remotely, not in your local VS Code Python process by virtue of opening the `.ipynb` file.
- Keep `Navisio_Baseline_10Q.zip`, scoring answer keys, audit spreadsheets and blind evaluation data **outside this working repo** (e.g. `~/Downloads/Codes/navisio-evaluation-private/`) to reduce answer-key leakage and overfitting. When ready, run evaluation separately.
- Never copy `.navisio_firefox_profile/`, `.env`, secrets or browser session state into this repo.

## Performance and fairness notes

Start with CPU-friendly TF-IDF/BM25 or equivalent; the team found no conclusive general superiority of heavy clause classifiers over TF-IDF. Benchmark answer accuracy, factual evidence and latency separately. Navisio UI measurements include UI-detection overhead and are not pure LLM response time.

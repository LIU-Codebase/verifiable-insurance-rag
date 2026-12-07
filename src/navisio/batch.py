"""Offline orchestration of the single-question comparison pipeline."""

import csv
import json
import re
from collections import Counter
from pathlib import Path
from time import perf_counter

from .assessment import assess, validate_links
from .cli import encoded, export
from .engine import Engine


def read_questions(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"question_id", "category", "question_en", "policy_ids"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(
                "Missing questions CSV columns: "
                + ", ".join(sorted(required - set(reader.fieldnames or ())))
            )
        return list(reader)


def resolve_documents(corpus, raw):
    ids = json.loads(raw)
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError("policy_ids must be a JSON array of document names")
    try:
        return [corpus.aliases[name] for name in ids]
    except KeyError as exc:
        raise ValueError(f"Unknown document name {exc}") from exc


def counts(values):
    return ", ".join(f"{k}={v}" for k, v in sorted(Counter(values).items()))


def summarize(rows, out, corpus, k, depth, outcomes):
    with (out / "benchmark_summary.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fields = [
        "question_id",
        "topic",
        "execution",
        "evidence",
        "facts",
        "comparisons",
        "outcomes",
        "coverage",
        "missing_capabilities",
        "seconds",
        "provenance",
    ]

    def table_line(values):
        return (
            "| "
            + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in values)
            + " |"
        )

    lines = [
        "# Development benchmark coverage",
        "",
        f"{len(rows)} questions · top-k {k} per product · expansion depth {depth} · corpus `{corpus.revision}`.",
        "",
        table_line(fields),
        table_line(["---"] * len(fields)),
        *(table_line(r[f] for f in fields) for r in rows),
        "",
        f"Execution · {counts(r['execution'] for r in rows)}",
        f"\nFunctional coverage · {counts(r['coverage'] for r in rows)}",
        f"\nComparison outcomes · {counts(outcomes.elements())}",
        f"\nProvenance · {counts(r['provenance'] for r in rows)}",
        "\n"
        + ", ".join(
            f"{sum(r[f] for r in rows)} {f}"
            for f in ("evidence", "facts", "comparisons")
        )
        + " across question runs.",
        f"\nSummed question time {sum(float(r['seconds']) for r in rows):.3f} s. Includes comparison, citation checks, assessment and policy report export with a shared index. Excludes registry loading and summary writing. Navisio end-to-end response latency is a separate workload.",
        "\nEach question folder includes assessment.json with facet-level references and error details. Lexical cues identify candidate evidence. A missing cue describes this retrieval only. Semantic support has not been independently checked.",
    ]
    (out / "benchmark_summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def run_batch(
    corpus,
    questions: Path,
    out: Path,
    k: int,
    depth: int,
    intents_path=None,
    *,
    retriever=None,
):
    records = read_questions(questions)
    if not records:
        raise ValueError("Empty questions CSV")
    rubric = json.loads(intents_path.read_text(encoding="utf8")) if intents_path else {}
    engine = Engine(corpus, retriever=retriever, expansion_depth=depth)
    out.mkdir(parents=True, exist_ok=True)
    ids = Counter(row["question_id"] for row in records)
    outcomes = Counter()
    rows = []
    for number, record in enumerate(records, 1):
        start = perf_counter()
        qid = record["question_id"] or ""
        valid = (
            bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", qid))
            and ids[qid] == 1
        )
        folder = out / (qid if valid else f".row-{number}")
        row = {
            "question_id": qid,
            "topic": record["category"],
            "folder": folder.name,
            "execution": "ok",
            "error": "",
            "evidence": 0,
            "facts": 0,
            "comparisons": 0,
            "outcomes": "",
            "provenance": "not_checked",
        }
        try:
            if not valid:
                raise ValueError("Unsafe, empty or duplicate question_id")
            docs = resolve_documents(corpus, record["policy_ids"] or "")
            question = (record["question_en"] or "").strip()
            if not question:
                raise ValueError("Empty question")
            result = engine.compare(question, docs, k)
            row["provenance"] = "validation_failed"
            validate_links(corpus, result)
            row["provenance"] = "verified" if result.evidence else "no_evidence"
            assessment = assess(result, rubric.get(question, []))
            # Batch diagnostics keep volatile measurements outside the result ledger.
            result.timings = {}
            row.update(
                evidence=len(result.evidence),
                facts=len(result.contract_facts),
                comparisons=len(result.comparisons),
                outcomes=counts(r.outcome for r in result.comparisons),
            )
        except Exception as exc:  # noqa: BLE001 - isolate each pipeline invocation.
            row.update(execution="error", error=f"{type(exc).__name__}: {exc}")
            assessment = {
                "coverage": "execution_error",
                "requires_review": True,
                "missing_capabilities": [],
                "facets": [],
            }
        try:
            if row["execution"] == "ok":
                export(result, folder)
            else:
                folder.mkdir(exist_ok=True)
                failure = encoded(
                    {
                        "status": "execution_error",
                        "error": row["error"],
                        "question_id": qid,
                    }
                )
                for filename in (
                    "result.json",
                    "facts.json",
                    "evidence.json",
                    "comparisons.json",
                ):
                    (folder / filename).write_text(failure, encoding="utf8")
                (folder / "report.md").write_text(
                    f"# Execution error\n\n{row['error']}\n", encoding="utf8"
                )
            (folder / "assessment.json").write_text(
                encoded(dict(question_id=qid, **assessment, error=row["error"])),
                encoding="utf8",
            )
        except OSError as exc:
            row.update(execution="error", error=f"{row['error']} {exc}".strip())
            assessment["coverage"] = "execution_error"
        row.update(
            coverage=assessment["coverage"],
            missing_capabilities=", ".join(assessment["missing_capabilities"]),
            seconds=f"{perf_counter() - start:.6f}",
        )
        if row["execution"] == "ok":
            outcomes.update(r.outcome for r in result.comparisons)
        rows.append(row)
    summarize(rows, out, corpus, k, depth, outcomes)
    return rows

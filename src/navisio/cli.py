import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .adapter import load_registry
from .engine import Engine
from .models import ComparisonResult


def encoded(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def markdown(result: ComparisonResult) -> str:
    lines = [
        "# Policy comparison",
        "",
        result.query.question,
        "",
        "Review required.",
        "",
        "| Product | Edition | Customer coverage | Retrieved passages |",
        "| --- | --- | --- | ---: |",
    ]
    for item in result.side_by_side:
        lines.append(
            f"| {item.product} | {item.edition} | Not established | {len(item.candidates)} |"
        )
    lines.extend(["", "## Contractual comparison", ""])
    for row in result.comparisons:
        lines.extend(
            [
                f"**{row.section} · {row.concept} · {row.outcome}**",
                "",
                row.explanation,
                "",
            ]
        )
        for side in row.products:
            if side.fact_ids:
                lines.append(
                    f"- {side.product} ({side.edition}) · {', '.join(side.fact_ids)} · "
                    f"{', '.join(side.evidence_ids)}"
                )
                if side.qualification_fact_ids:
                    lines.append(
                        "  - Qualifying facts: "
                        + ", ".join(side.qualification_fact_ids)
                    )
                if side.numeric_contexts:
                    lines.append(
                        "  - Measurement terms: "
                        + "; ".join(", ".join(c) for c in side.numeric_contexts)
                    )
                if side.exclusion_evidence:
                    lines.append(
                        "  - Exclusions: " + ", ".join(side.exclusion_evidence)
                    )
                if side.schedule_parameters:
                    lines.append(
                        "  - Schedule parameters: "
                        + ", ".join(side.schedule_parameters)
                    )
        lines.extend(f"- {gap}" for gap in row.unresolved)
        lines.append("")
    if result.relationships:
        lines.extend(["### Qualifications in the selected passages", ""])
    for rel in result.relationships:
        target = rel.target_section or rel.target_article or "following guarantees"
        if rel.target_subclause:
            target += f"({rel.target_subclause})"
        lines.append(
            f"- {rel.doc_id}, article {rel.source_article} → {target} · {rel.relation} · {rel.resolution}."
        )
        if rel.relation == "requires_activation":
            lines.extend(
                ["", *(f"> {line}" for line in rel.condition_wording.splitlines()), ""]
            )
    lines.append("")
    for item in result.side_by_side:
        lines.extend(["", f"## {item.insurer} · {item.product}", ""])
        lines.extend(note + "\n" for note in item.review_notes)
        if not item.candidates:
            lines.append("No matching passages retrieved.")
        facts = [f for f in result.contract_facts if f.doc_id == item.doc_id]
        if facts:
            lines.extend(["### Product wording and conditions", ""])
            for fact in facts:
                value = fact.normalized_value or fact.concept
                lines.append(
                    f"- **{fact.fact_type}** · {value} · {fact.review_status} "
                    f"({fact.applicability}, customer applicability {fact.customer_applicability}). "
                    f"Article {fact.article or 'unnumbered'}, chunk pages {', '.join(map(str, fact.pages))}. "
                    f"`{fact.fact_id}`"
                )
                if fact.interruption:
                    t = fact.interruption
                    for label, value in (
                        ("Depends on", t.referenced_section),
                        ("Purchase condition", t.purchase_requirement),
                        ("Measurement", t.measurement_basis),
                    ):
                        if value:
                            lines.append(f"  - {label}: {value}")
                    if t.parameters:
                        lines.append("  - Formula inputs: " + ", ".join(t.parameters))
            lines.extend(
                [
                    "",
                    "The fact ledger contains the exact wording and evidence links for each row.",
                    "",
                ]
            )
        for conflict in result.potential_conflicts:
            if conflict.doc_id == item.doc_id:
                lines.append(
                    f"Potential numerical conflict for {conflict.concept}. Review {', '.join(conflict.fact_ids)}."
                )
        for ev in (e for e in result.evidence if e.doc_id == item.doc_id):
            pages = ", ".join(map(str, ev.pages))
            preview = ev.quote[:750]
            lines.extend(
                [
                    f"**{ev.heading_path}**",
                    "",
                    f"Physical PDF pages {pages} · `{ev.chunk_id}`",
                    "",
                    f"{ev.retrieval_reason}. Provisional roles: {', '.join(ev.classifications)}.",
                    "",
                    *(f"> {line}" for line in preview.splitlines()),
                    "",
                ]
            )
            if len(preview) < len(ev.quote):
                lines.extend(["Passage continues in the evidence ledger.", ""])
            for q in ev.qualifications:
                lines.append(f"- {q.kind} ({q.source_field}): {q.cue}")
            for link in ev.related_evidence:
                lines.append(f"- {link.relation} → `{link.evidence_id}`")
            lines.extend(f"- {note}" for note in ev.reference_notes)
            lines.append("")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            *("- " + limitation for limitation in result.limitations),
        ]
    )
    return "\n".join(lines) + "\n"


def export(result: ComparisonResult, folder: Path):
    payload = asdict(result)
    files = {
        "result.json": encoded(payload),
        "report.md": markdown(result),
        "comparisons.json": encoded(
            {
                "revision": result.revision,
                "comparisons": payload["comparisons"],
                "relationships": payload["relationships"],
            }
        ),
        "facts.json": encoded(
            {
                "revision": result.revision,
                "facts": payload["contract_facts"],
                "potential_conflicts": payload["potential_conflicts"],
            }
        ),
        "evidence.json": encoded(
            {
                "revision": result.revision,
                "evidence": payload["evidence"],
                "audit": payload["audit"],
            }
        ),
    }
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder) as stage:
        for name, content in files.items():
            (Path(stage) / name).write_text(content, encoding="utf8")
        for name in files:
            (Path(stage) / name).replace(folder / name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="navisio-compare")
    parser.add_argument(
        "--registry", type=Path, default=Path("data/document_registry.json")
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate")
    batch = commands.add_parser("batch")
    batch.add_argument(
        "--questions", type=Path, default=Path("eval/dev/questions_only.csv")
    )
    batch.add_argument(
        "--intents",
        type=Path,
        help="Evaluation-only requested facets (default: coverage_intents.json beside the CSV, if present)",
    )
    batch.add_argument("--out", type=Path, default=Path("outputs/phase2c"))
    batch.add_argument("--top-k", type=int, default=14)
    batch.add_argument("--expansion-depth", type=int, default=2)
    for name in ("retrieve", "compare"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--question", required=True)
        cmd.add_argument("--documents", nargs="+", required=True)
        cmd.add_argument("--expansion-depth", type=int, default=1)
        cmd.add_argument("--top-k", type=int, default=3)
        if name == "compare":
            cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        started = perf_counter()
        corpus = load_registry(args.registry)
        if args.command == "validate":
            print(
                encoded(
                    {
                        "revision": corpus.revision,
                        "documents": {
                            d.doc_id: {
                                "segments": len(d.segments),
                                "chunks": len(d.chunks),
                            }
                            for d in corpus.documents.values()
                        },
                        "warnings": corpus.warnings,
                    }
                ),
                end="",
            )
            return 0
        if args.command == "batch":
            from .batch import run_batch

            sibling = args.questions.with_name("coverage_intents.json")
            intents = args.intents or (sibling if sibling.exists() else None)
            rows = run_batch(
                corpus,
                args.questions,
                args.out,
                args.top_k,
                args.expansion_depth,
                intents,
            )
            errors = sum(row["execution"] == "error" for row in rows)
            print(
                f"{len(rows)} questions · {errors} errors · {args.out / 'benchmark_summary.md'}"
            )
            return int(bool(errors))
        result = Engine(corpus, expansion_depth=args.expansion_depth).compare(
            args.question, args.documents, args.top_k
        )
        result.timings["wall_seconds"] = perf_counter() - started
        if args.command == "retrieve":
            print(encoded(asdict(result)), end="")
        else:
            export(result, args.out)
            print(
                f"{result.status} · {len(result.evidence)} retrieved passages · {args.out / 'report.md'}"
            )
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    return 0

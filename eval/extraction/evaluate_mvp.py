"""Reproduce the offline end-to-end development run and frozen synthetic diagnostics."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from run import HERE, synthetic_inputs

from navisio.adapter import load_registry
from navisio.assessment import assess
from navisio.batch import read_questions, resolve_documents
from navisio.facts import extract_facts
from navisio.frozen import digest, save_new, unpack
from navisio.verification import verify_claim
from navisio.workflow import analyze


def replay_section(case, audit, source, result, totals):
    """Compare only runs with the same question and ordered source passages."""
    if (
        source["question"] != result["query"]["question"]
        or source["evidence"] != result["evidence"]
    ):
        raise ValueError(
            "Pilot and end-to-end report have different questions or evidence"
        )
    ledger = {e["evidence_id"]: e for e in result["evidence"]}
    lines = [
        "## Recorded GPU extraction on matching evidence",
        "",
        (
            f"The full pilot had **{totals['bound']}/{totals['requests']} requests yielding at least one source-bound fact**. "
            f"This question contributed {len(case['attempts'])} request(s). "
            "Local replay checks JSON, schema and source binding. Contractual findings below are machine assessments."
        ),
        "",
    ]
    for f in case["accepted"]:
        eid = f["governing_evidence_id"]
        assessment = audit["verification"][f["fact_id"]]
        value = f["normalized_value"]
        lines.append(
            f"- Model proposal **{f['concept']}** · value `{json.dumps(value, ensure_ascii=False)}` · "
            f"**{assessment['status']}**. Governing article {f['article']} (`{eid}`)."
        )
        for rule in result["contract_facts"]:
            if rule["governing_evidence_id"] != eid:
                continue
            if rule["normalized_value"] and value is None:
                lines.append(
                    f"  - The rules extracted **{rule['normalized_value']}**. "
                    "The model left this value null."
                )
            for gate in rule["activation_conditions"]:
                if not any(
                    q["role"] == "activation" and q["source"]["evidence_id"] == gate
                    for q in f["qualifications"]
                ):
                    lines.append(
                        "  - The model omitted the structured activation condition. "
                        f"The governing schedule requirement reads “{ledger[gate]['quote']}” (`{gate}`). "
                        "Customer election remains unknown."
                    )
        lines.append("  - " + assessment["explanation"])
    return "\n".join(lines) + "\n\n"


def include_pilot(out, journal, rows):
    directory = out / "gpu-replay"
    subprocess.run(
        [
            sys.executable,
            "experiments/colab/checkpoint_b.py",
            "import-ollama",
            str(journal),
            "--out",
            str(directory),
        ],
        check=True,
    )
    audit = json.loads((directory / "audit.json").read_text())
    attempts = [a for case in audit["cases"].values() for a in case["attempts"]]
    totals = {
        "requests": len(attempts),
        "bound": sum(bool(a.get("accepted_fact_ids")) for a in attempts),
        "json_valid": sum(a["json_valid"] for a in attempts),
        "schema_valid": sum(a["schema_valid"] for a in attempts),
        "abstentions": sum(len(c["abstentions"]) for c in audit["cases"].values()),
        "gpu_extraction_seconds": sum(a["seconds"] for a in attempts),
        "machine_status": dict(
            Counter(v["status"] for v in audit["verification"].values())
        ),
        "verifier_calls": len(audit.get("verifier_calls", {})),
        "fixture_verifier_calls": len(audit.get("fixture_calls", {})),
        "human_reviewed": False,
    }
    for r in rows:
        key = r["case"]
        if key not in audit["cases"]:
            continue
        case = audit["cases"][key]
        source = json.loads(
            (Path("outputs/phase3b/cpu") / key / "input.json").read_text()
        )["input"]
        if digest(source) != case["input_hash"]:
            raise ValueError("Frozen pilot hash mismatch")
        folder = out / key
        result = json.loads((folder / "result.json").read_text())
        section = replay_section(case, audit, source, result, totals)
        path = folder / "report.md"
        path.write_text(
            path.read_text().replace(
                "## Comparison findings", section + "## Comparison findings", 1
            )
        )
        result["evaluation_replay"] = {
            "case": key,
            "pilot_totals": totals,
            "input_hash": case["input_hash"],
            "audit": "../gpu-replay/audit.json",
        }
        (folder / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
    return totals


def evaluate(out, journal=None):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    corpus = load_registry(Path("data/document_registry.json"))
    rubric = json.loads(Path("eval/dev/coverage_intents.json").read_text())
    rows = []
    for q in read_questions(Path("eval/dev/questions_only.csv")):
        before = perf_counter()
        question = q["question_en"]
        result, data = analyze(
            corpus,
            question,
            resolve_documents(corpus, q["policy_ids"]),
            14,
            2,
            out / q["question_id"],
        )
        assessment = assess(result, rubric.get(question, []))
        claims = data["verification"]["claims"]
        rows.append(
            {
                "case": q["question_id"],
                "execution": "ok",
                "input_hash": data["input_hash"],
                "coverage": assessment["coverage"],
                "missing_facets": assessment["missing_capabilities"],
                "source_verified_passages": len(result.audit),
                "structurally_validated_rule_facts": len(claims),
                "machine_status": dict(Counter(c["status"] for c in claims)),
                "flagged_qualification_omissions": sum(
                    bool(c["missing_qualifications"]) for c in claims
                ),
                "elapsed_seconds": perf_counter() - before,
            }
        )
    synthetic = []
    for split, path in [
        ("development", HERE / "development.json"),
        ("held-out", HERE / "holdout/cases.json"),
    ]:
        for key, reg, bundle in synthetic_inputs(out / split, path):
            frozen = unpack(bundle, reg)
            evidence = bundle["input"]["evidence"]
            facts = extract_facts(list(frozen.evidence))
            checked = [verify_claim(asdict(f), evidence) for f in facts]
            synthetic.append(
                {
                    "case": key,
                    "split": split,
                    "input_hash": frozen.input_hash,
                    "source_verified_passages": len(evidence),
                    "rule_facts": len(facts),
                    "assessments": checked,
                    "outcome": "facts_available" if facts else "unresolved",
                }
            )
    summary = {
        "mode": "offline_rules",
        "development": rows,
        "synthetic": synthetic,
        "total_seconds": perf_counter() - start,
        "coverage": dict(Counter(r["coverage"] for r in rows)),
        "machine_status": dict(
            sum((Counter(r["machine_status"]) for r in rows), Counter())
        ),
        "human_reviewed": False,
        "correct_abstentions": None,
        "independent_accuracy": None,
        "llm_calls": 0,
        "inference_failures": 0,
        "verifier_disagreements": None,
    }
    if journal:
        summary["gpu_replay"] = include_pilot(out, journal, rows)
    save_new(out / "summary.json", summary)
    lines = [
        "# Offline comparison evaluation",
        "",
        "| Question | Functional coverage | Verified passages | Facts | Machine assessments | Seconds |",
        "|---|---|---:|---:|---|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['case']} | {r['coverage']} | {r['source_verified_passages']} | "
            f"{r['structurally_validated_rule_facts']} | {r['machine_status']} | {r['elapsed_seconds']:.2f} |"
        )
    lines += ["", "## Synthetic and unfamiliar wording", ""]
    lines += [
        f"- {s['case']} ({s['split']}) · {s['rule_facts']} rule facts from {s['source_verified_passages']} verified passages · {s['outcome']}."
        for s in synthetic
    ]
    lines += [
        "",
        (
            "Each development run validates all retrieved quotations against source and checks fact and comparison links. "
            "Functional coverage uses the development rubric after generation. Correct abstentions, unsupported-claim rates and factual accuracy require independent review. "
            "No model calls were attempted in this offline benchmark. The separate five-request GPU pilot uses a different workload."
        ),
    ]
    if journal:
        totals = summary["gpu_replay"]
        lines += [
            "",
            "## Recorded GPU pilot",
            "",
            (
                f"{totals['bound']}/{totals['requests']} requests yielded at least one source-bound fact. "
                f"Machine claim assessments: {totals['machine_status']}. "
                f"{totals['abstentions']} abstentions; {totals['verifier_calls']} recorded extracted-claim verifier calls and {totals['fixture_verifier_calls']} verifier-only challenge calls."
            ),
            "",
            "See the [claim review](gpu-replay/report.md) and the matching policy comparison for the values and conditions omitted by the proposals.",
        ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot-journal", type=Path)
    args = parser.parse_args()
    evaluate(args.out, args.pilot_journal)

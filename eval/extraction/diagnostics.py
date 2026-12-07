"""Score persisted replay artifacts. All label-based checks here are provisional."""

import argparse
import json
from collections import Counter
from pathlib import Path

from navisio.frozen import digest, save_new


def rate(n, total):
    return {"numerator": n, "denominator": total, "rate": n / total if total else None}


def citations(proposal):
    if isinstance(proposal, dict):
        if "evidence_id" in proposal or "quote" in proposal:
            yield proposal
        else:
            for member in proposal.values():
                yield from citations(member)
    elif isinstance(proposal, list):
        for member in proposal:
            yield from citations(member)


def diagnostics(runs, labels, inputs):
    status = Counter()
    agreement = Counter()
    usage = Counter()
    refs = valid_refs = valid_shape = accepted = proposed = abstained = baseline = 0
    seconds = 0.0
    examples = {}
    synthetic = {}
    for case, result in runs.items():
        bundle = inputs[case]
        if (
            result["input_hash"] != bundle["input_hash"]
            or digest(bundle["input"]) != bundle["input_hash"]
        ):
            raise ValueError("Cannot score mismatched evidence")
        ledger = {e["evidence_id"]: e for e in bundle["input"]["evidence"]}
        baseline += len(result.get("deterministic", []))
        rows = result.get("products", [])
        for row in rows:
            status[row["status"]] += 1
            seconds += row["inference_seconds"]
            usage.update(row.get("usage", {}))
            valid_shape += row.get("valid_structured_output", False)
            proposed += len(row.get("proposed", {}).get("facts", []))
            accepted += len(row.get("accepted", []))
            abstained += len(row.get("abstentions", []))
            agreement.update(d["diagnostic"] for d in row.get("disagreements", []))
            for ref in citations(row.get("proposed")):
                refs += 1
                eid, quote = ref.get("evidence_id"), ref.get("quote")
                e = ledger.get(eid) if isinstance(eid, str) else None
                if (
                    e
                    and e["doc_id"] == row["doc_id"]
                    and isinstance(quote, str)
                    and quote
                    and e["quote"].find(quote) >= 0
                    and e["quote"].find(quote, e["quote"].find(quote) + 1) < 0
                ):
                    valid_refs += 1
        examples[case] = {
            "baseline": len(result.get("deterministic", [])),
            "accepted": sum(len(r.get("accepted", [])) for r in rows),
            "status": [r["status"] for r in rows],
        }
        if case in labels:
            label = labels[case]
            modes = {}
            if "deterministic" in result:
                modes["deterministic"] = result["deterministic"]
            if any(r["status"] == "audited" for r in rows):
                modes["llm"] = [f for r in rows for f in r.get("accepted", [])]
            synthetic[case] = {}
            for mode, facts in modes.items():
                details = []
                for t in label["targets"]:
                    matched = [
                        f
                        for f in facts
                        if f["article"] == t["article"] and t["anchor"] in f["wording"]
                    ]
                    named_sources = [
                        q["source"]["quote"]
                        for f in matched
                        for q in f.get("qualifications", [])
                    ]
                    # Rules record qualification evidence IDs, the LLM records spans.
                    if mode == "deterministic":
                        named_sources.extend(
                            ledger[eid]["quote"]
                            for f in matched
                            for attr in (
                                "activation_conditions",
                                "applicable_conditions",
                                "related_exceptions",
                                "related_exclusions",
                            )
                            for eid in f[attr]
                        )
                    missing = [
                        q
                        for q in t["qualifiers"]
                        if not any(q in source for source in named_sources)
                    ]
                    details.append(
                        {
                            "anchor": t["anchor"],
                            "observed": bool(matched),
                            "missing_qualification_phrases": missing,
                        }
                    )
                reasons = (
                    [a["reason"] for r in rows for a in r.get("abstentions", [])]
                    if mode == "llm"
                    else None
                )
                synthetic[case][mode] = {
                    "targets": details,
                    "expected_abstention": label["abstain"],
                    "observed_reasons": reasons,
                }
    attempted = sum(status.values()) - status["no_input"]
    return {
        "request_status": dict(status),
        "valid_output_per_attempt": rate(valid_shape, attempted),
        "valid_output_per_returned": rate(
            valid_shape, attempted - status["provider_error"]
        ),
        "exact_citations_in_parseable_proposals": rate(valid_refs, refs),
        "structurally_accepted_facts": rate(accepted, proposed),
        "baseline_facts": baseline,
        "audited_abstentions": abstained,
        "governing_passage_agreement": dict(agreement),
        "provider_wall_seconds_including_timeouts": seconds,
        "usage_in_returned_responses": dict(usage),
        "per_case": examples,
        "synthetic_provisional_phrase_checks": synthetic,
        "independent_accuracy": {
            "correct_facts": None,
            "unsupported_fact_rate": None,
            "qualification_completeness": None,
            "correct_abstentions": None,
            "incorrect_abstentions": None,
            "extraction_completeness": None,
        },
        "limitations": "No independently reviewed labels. Quote and phrase checks do not establish semantic support. Missing and incomplete responses are excluded from proposal-level denominators. Deterministic extraction emits no explicit abstention taxonomy.",
    }


def score_directory(directory):
    paths = sorted(directory.glob("*/extraction.json"))
    if not paths:
        raise ValueError("No extraction artifacts")
    runs = {p.parent.name: json.loads(p.read_text()) for p in paths}
    inputs = {
        p.parent.name: json.loads((p.parent / "input.json").read_text()) for p in paths
    }
    labels = json.loads(Path(__file__).with_name("provisional_labels.json").read_text())
    summary = diagnostics(runs, labels, inputs)
    save_new(directory / "diagnostics.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(score_directory(parser.parse_args().directory)["request_status"])

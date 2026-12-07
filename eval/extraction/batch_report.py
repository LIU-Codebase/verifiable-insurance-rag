"""Compare transport and structural validation for two replays of one frozen input."""

import argparse
import json
from collections import Counter
from pathlib import Path

from navisio.frozen import save_new


def compare_runs(original, batched):
    if original["input_hash"] != batched["input_hash"]:
        raise ValueError("Extraction inputs differ")
    rows = batched["products"]
    batches = [b for r in rows for b in r["batches"]]
    attempts = [a for b in batches for a in b["attempts"]]
    tokens = Counter()
    for a in attempts:
        tokens.update(a.get("usage", {}))
    return {
        "input_hash": original["input_hash"],
        "model": batched["settings"],
        "prior_product_status": dict(
            Counter(p["status"] for p in original["products"])
        ),
        "prior_accepted_facts": sum(
            len(p.get("accepted", [])) for p in original["products"]
        ),
        "batched_product_status": dict(Counter(r["status"] for r in rows)),
        "batch_status": dict(Counter(b["status"] for b in batches)),
        "attempt_status": dict(Counter(a["status"] for a in attempts)),
        "finish_reasons": dict(
            Counter(a["finish_reason"] for a in attempts if "finish_reason" in a)
        ),
        "provider_calls": len(attempts),
        "valid_structured_responses": sum(
            a["status"] in {"audited", "invalid_proposal"} for a in attempts
        ),
        "rejected_proposals": sum(len(a.get("rejected", [])) for a in attempts),
        "prior_provider_wall_seconds": sum(
            p["inference_seconds"] for p in original["products"]
        ),
        "prior_settings": original.get("settings"),
        "retry_calls": sum(max(0, len(b["attempts"]) - 1) for b in batches),
        "batches_with_omitted_context": sum(
            bool(b["omitted_context"]) for b in batches
        ),
        "unprocessed_ranges": sum(len(r["unprocessed"]) for r in rows),
        "structurally_accepted_facts": sum(len(r["accepted"]) for r in rows),
        "audited_abstentions": sum(len(r["abstentions"]) for r in rows),
        "all_batches_audited": batched["all_batches_audited"],
        "provider_wall_seconds": sum(a["seconds"] for a in attempts),
        "reported_tokens": dict(tokens),
        "independently_reviewed_accuracy": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("batched", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save_new(
        args.out,
        compare_runs(
            json.loads(args.original.read_text()), json.loads(args.batched.read_text())
        ),
    )

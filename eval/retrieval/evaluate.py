"""Score two completed, paired batch runs against evaluation-only passage judgments."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from navisio.adapter import load_registry


def evaluate(run, judgments, registry):
    corpus = load_registry(registry)
    targets = defaultdict(set)
    with judgments.open() as stream:
        for row in csv.DictReader(stream):
            cid = row["chunk_id"]
            doc = corpus.documents[row["doc_id"]]
            if cid not in doc.chunks:
                raise ValueError(f"Unknown judged chunk {cid}")
            targets[row["question_id"], doc.doc_id].add(cid)
    rows = []
    for (qid, did), wanted in sorted(targets.items()):
        doc = corpus.documents[did]
        roots = {doc.chunks[c].heading_path.partition(">")[0].strip() for c in wanted}
        row = {"question": qid, "product": did, "targets": len(wanted)}
        question = None
        for mode in ("lexical", "hybrid"):
            result = json.loads((run / mode / qid / "result.json").read_text())
            if result["revision"] != corpus.revision or question not in (
                None,
                result["query"],
            ):
                raise ValueError("Unpaired questions or registry snapshots")
            question = result["query"]
            side = next(s for s in result["side_by_side"] if s["doc_id"] == did)
            if mode == "hybrid" and any(
                "unavailable" in n and "lexical retrieval" in n
                for n in side["review_notes"]
            ):
                raise ValueError("Hybrid run fell back to lexical retrieval")
            evidence = [e for e in result["evidence"] if e["doc_id"] == did]
            found = {e["chunk_id"] for e in evidence} & wanted
            row.update(
                {
                    mode + "_hits": len(found),
                    mode + "_retrieved": len(evidence),
                    mode + "_characters": sum(len(e["quote"]) for e in evidence),
                    mode + "_outside_judged_roots": sum(
                        e["section_heading"] not in roots for e in evidence
                    ),
                    mode + "_found": " ".join(sorted(found)),
                }
            )
        rows.append(row)
    with (run / "retrieval_quality.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for mode in ("lexical", "hybrid"):
        print(
            mode,
            {
                k: sum(r[k] for r in rows)
                for k in rows[0]
                if k == "targets" or (k.startswith(mode) and not k.endswith("found"))
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument(
        "--judgments", type=Path, default=Path("eval/retrieval/passage_judgments.csv")
    )
    parser.add_argument(
        "--registry", type=Path, default=Path("data/document_registry.json")
    )
    args = parser.parse_args()
    evaluate(args.run, args.judgments, args.registry)

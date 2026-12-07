"""Identical-input diagnostics. Reference labels are opened only after extraction."""

import argparse
import json
from dataclasses import asdict, replace
from itertools import chain
from pathlib import Path

from diagnostics import score_directory

from navisio.adapter import load_registry
from navisio.engine import evidence_for
from navisio.extraction import replay
from navisio.frozen import freeze, save_new, unpack
from navisio.models import Query
from navisio.provider import ChatProvider
from navisio.replay_cli import model_arguments, settings

HERE = Path(__file__).resolve().parent


def synthetic_inputs(out, path=HERE / "development.json"):
    cases = json.loads(path.read_text())
    reg = out / "synthetic" / "data"
    documents = []
    for case in cases:
        did = case["id"]
        entry = {
            "doc_id": did,
            "insurer": "Synthetic mutual",
            "product": did,
            "edition": "draft A",
        }
        segments, chunks = [], []
        for i, (heading, article, text) in enumerate(case["clauses"], 1):
            base = {
                "doc_id": did,
                "text": text,
                "pages": [i],
                "source_block_ids": [f"b{i}"],
            }
            segments.append(
                {
                    **base,
                    "id": f"s{i}",
                    "number": article,
                    "role": "article",
                    "parent": None,
                    "provenance": [{"block_id": f"b{i}", "prov": [{"page": i}]}],
                }
            )
            chunks.append(
                {
                    **base,
                    "chunk_id": f"c{i}",
                    "logical_segment_id": f"s{i}",
                    "heading_path": heading,
                }
            )
        for name, records in (("segments", segments), ("chunks", chunks)):
            file = f"{did}-{name}.json"
            save_new(reg / file, records)
            entry[name] = "data/" + file
        documents.append(entry)
    save_new(reg / "registry.json", {"registry_version": "1.0", "documents": documents})
    corpus = load_registry(reg / "registry.json")
    for case in cases:
        doc = corpus.documents[case["id"]]
        evidence = []
        for chunk in doc.chunks.values():
            e = evidence_for(
                chunk,
                Query(case["question"], (), (), "lookup", (), ()),
                full_chunk=True,
            )
            evidence.append(
                asdict(
                    replace(
                        e,
                        article=doc.segments[e.logical_segment_id].number,
                        edition=doc.edition,
                        section_heading=chunk.heading_path.partition(">")[0].strip(),
                        provenance="provenance_verified",
                    )
                )
            )
        result = {
            "revision": corpus.revision,
            "query": {"question": case["question"]},
            "side_by_side": [{"doc_id": doc.doc_id, "edition": doc.edition}],
            "evidence": evidence,
        }
        yield (
            doc.doc_id,
            corpus,
            freeze(
                result,
                {
                    "mode": "synthetic_supplied_order",
                    "selection": "all supplied passages",
                },
            ),
        )


def real_inputs(run, mode):
    corpus = load_registry(Path("data/document_registry.json"))
    config = json.loads((run / "configuration.json").read_text())
    retrieval = {k: v for k, v in config.items() if k != "timings"}
    results = sorted((run / mode).glob("*/result.json"))
    if not results:
        raise ValueError("No frozen retrieval results found")
    for path in results:
        yield (
            path.parent.name,
            corpus,
            freeze(json.loads(path.read_text()), {**retrieval, "mode": mode}),
        )


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase3a", type=Path, default=Path("outputs/phase3a/final"))
    parser.add_argument("--retrieval", choices=["lexical", "hybrid"], default="lexical")
    parser.add_argument(
        "--mode", choices=["deterministic", "both", "llm"], default="both"
    )
    model_arguments(parser)
    args = parser.parse_args()
    config = settings(args)
    args.out.mkdir(parents=True, exist_ok=False)
    for key, corpus, bundle in chain(
        synthetic_inputs(args.out), real_inputs(args.phase3a, args.retrieval)
    ):
        input_data = unpack(bundle, corpus)
        save_new(args.out / key / "input.json", bundle)
        result = replay(input_data, args.mode, ChatProvider(), config)
        save_new(args.out / key / "extraction.json", result)
        print(key, [p["status"] for p in result.get("products", [])], flush=True)
    summary = score_directory(args.out)
    print(summary["request_status"])


if __name__ == "__main__":
    run()

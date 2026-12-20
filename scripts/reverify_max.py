"""Re-check the model's quotes in a finished max-mode run with the current verifier; no GPU or model needed.

    python scripts/reverify_max.py outputs/max_eval/all_results.jsonl --out outputs/max_eval_reverified

The model's output (answers, statuses, points with chunk ids and quotes) is taken unchanged from the file; only
the verification is redone: a point is kept only if its quote matches, word for word, a chunk that was shown to the
model for that document. Writes all_results.jsonl, summary.json, timings.csv and reports/ like run_max_eval.py.
--char-budget sets the prompt budget the run used (default: the 10240-token context of run_max_eval.py); a larger
budget only adds chunks that may have been cut from the prompt, so a smaller value is the strict choice.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_max_eval import write_tables

from navisio.adapter import load_registry
from navisio.neural.answer import AnswerWriter, build_messages, markdown, verify
from navisio.report import build, to_html, to_markdown


def raw_output(ans: dict) -> dict:
    """The model's JSON as it was returned: verified and rejected points with their cited chunk and quote."""
    docs = []
    for d in ans.get("documents", []):
        points = [
            {
                "statement": p["statement"],
                "chunk_id": p.get("cited_chunk_id", p["source"]["chunk_id"]),
                "quote": p["source"]["quote"],
            }
            for p in d.get("points", [])
        ]
        points += [
            {k: p.get(k, "") for k in ("statement", "chunk_id", "quote")}
            for p in d.get("rejected_points", [])
        ]
        docs.append(
            {
                "doc_id": d["doc_id"],
                "answer": d.get("answer", ""),
                "status": d.get("status"),
                "points": points,
            }
        )
    return {"documents": docs, "comparison": ans.get("comparison", "")}


def reverify_row(corpus, row: dict, char_budget: int, products: dict) -> dict:
    result = row["max"]
    review = result.get("review_supplement") or {}
    old = review.get("model_answer")
    found = review.get("governing_provisions")
    if not old or old.get("error") or not found:
        return row
    _, chunks = build_messages(corpus, found, result["question"], char_budget)
    checked = verify(raw_output(old), found, chunks, corpus)
    keep = {
        k: old[k]
        for k in ("model", "seconds", "attempts", "eval_tokens", "prompt_tokens")
        if k in old
    }
    new = {**keep, **checked, "reverified": True}
    result["report_markdown"] = result["report_markdown"].replace(
        markdown(old, products), markdown(new, products)
    )
    review["model_answer"] = new
    result["report"] = build(result)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("results", help="all_results.jsonl of a max-mode run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--registry", default=str(ROOT / "data" / "document_registry.json"))
    ap.add_argument(
        "--char-budget", type=int, default=AnswerWriter(client=object()).char_budget
    )
    args = ap.parse_args(argv)

    src = Path(args.results)
    out = Path(args.out)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    corpus = load_registry(args.registry)
    products = {
        d.doc_id: f"{d.insurer} · {d.product}" for d in corpus.documents.values()
    }
    rows = [
        json.loads(line)
        for line in src.read_text(encoding="utf-8").splitlines()
        if line
    ]
    with open(out / "all_results.jsonl", "w", encoding="utf-8") as fh:
        for row in rows:
            row = reverify_row(corpus, row, args.char_budget, products)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            (out / "reports" / f"{row['question_id']}.html").write_text(
                to_html(row["max"]["report"]), encoding="utf-8"
            )
            (out / "reports" / f"{row['question_id']}.md").write_text(
                to_markdown(row["max"]["report"]), encoding="utf-8"
            )
    meta, llm, identity = {}, None, None
    old_summary = src.parent / "summary.json"
    if old_summary.exists():
        s = json.loads(old_summary.read_text(encoding="utf-8"))
        meta = {
            k: s.get(k)
            for k in (
                "embed",
                "rerank",
                "device",
                "gpu",
                "index_build_seconds",
                "corpus_revision",
            )
        }
        llm, identity = s.get("llm"), s.get("llm_identity")
        if (src.parent / "rankings.json").exists():
            shutil.copy(src.parent / "rankings.json", out / "rankings.json")
    print(json.dumps(write_tables(out, meta, llm, identity), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

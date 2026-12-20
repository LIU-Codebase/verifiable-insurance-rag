"""Run the 37 evaluation questions in fast mode and in max-performance mode; collect answers and timings.

    python scripts/run_max_eval.py --device cuda                      # Colab T4: BGE-M3 + reranker + Qwen 14B
    python scripts/run_max_eval.py --device cuda --llm qwen2.5:32b-instruct-q4_K_M   # 40-48 GB GPU
    python scripts/run_max_eval.py --device cpu --skip-llm            # ranking only, no Ollama

Phases (so everything fits on a 16 GB GPU):
1. fast mode (the CPU engine) for every question: baseline answers and timings;
2. neural ranking for every question (embedder + reranker), then the models are freed;
3. model answers through the local Ollama server, reusing phase-2 rankings.

Outputs in --out (default outputs/max_eval):
  all_results.jsonl   one line per question: fast and max results (send this file back for scoring)
  timings.csv         per-question seconds for each phase
  summary.json        totals: verified/rejected quotes, conflicts, unsupported answers, models, GPU
  reports/<id>.html   the max-mode report per question (and .md)
"""

import argparse
import csv
import gc
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from navisio.neural.answer import LLM_MODEL, AnswerWriter
from navisio.neural.retrieval import (
    EMBED_MODEL,
    RERANK_MODEL,
    NeuralRanker,
    STEmbedder,
    STReranker,
)
from navisio.report import to_html, to_markdown
from navisio.service import Service

DOCS = ["zurich_impresa_2023", "allianz_impresa_sicura_2026"]


class CachedRanker:
    """Replays phase-2 rankings so phase 3 needs no embedding models in memory."""

    def __init__(self, cache: dict):
        self.cache = cache

    def candidates(self, corpus, doc_ids, question, k=3):
        return self.cache[question]


def gpu_name() -> str | None:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 - informational only
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--registry", default=str(ROOT / "data" / "document_registry.json"))
    ap.add_argument(
        "--questions", default=str(ROOT / "eval" / "holdout" / "questions_all.csv")
    )
    ap.add_argument("--out", default=str(ROOT / "outputs" / "max_eval"))
    ap.add_argument(
        "--embed", default=EMBED_MODEL, help="sentence-transformers bi-encoder"
    )
    ap.add_argument(
        "--rerank", default=RERANK_MODEL, help="cross-encoder ('none' to skip)"
    )
    ap.add_argument("--llm", default=LLM_MODEL, help="Ollama model tag")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument(
        "--context", type=int, default=12288, help="LLM context window (tokens)"
    )
    ap.add_argument(
        "--device", default="cuda", help="cuda or cpu (embedding and reranking)"
    )
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--only", nargs="*", help="question ids to run (default: all)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    with open(args.questions, encoding="utf-8-sig") as fh:
        questions = list(csv.DictReader(fh))
    if args.only:
        questions = [q for q in questions if q["question_id"] in set(args.only)]
    service = Service(args.registry)
    rows = {
        q["question_id"]: {
            "question_id": q["question_id"],
            "split": q.get("split"),
            "question": q["question_en"],
        }
        for q in questions
    }

    print(f"[1/3] fast mode on {len(questions)} questions", flush=True)
    for q in questions:
        service.analyze(q["question_en"], DOCS)  # warm-up
        break
    for q in questions:
        t = time.perf_counter()
        r = service.analyze(q["question_en"], DOCS)
        rows[q["question_id"]]["fast_seconds"] = round(time.perf_counter() - t, 3)
        rows[q["question_id"]]["fast"] = r

    print(
        f"[2/3] neural ranking: {args.embed} + {args.rerank} on {args.device}",
        flush=True,
    )
    t = time.perf_counter()
    embedder = STEmbedder(args.embed, device=args.device)
    reranker = (
        None if args.rerank == "none" else STReranker(args.rerank, device=args.device)
    )
    ranker = NeuralRanker(embedder, reranker, cache_dir=out / "embedding_cache")
    ranker.warm(service.corpus, [service.corpus.aliases[d] for d in DOCS])
    load_index = time.perf_counter() - t
    cache = {}
    doc_ids = [service.corpus.aliases[d] for d in DOCS]
    for q in questions:
        t = time.perf_counter()
        cache[q["question_en"]] = ranker.candidates(
            service.corpus, doc_ids, q["question_en"]
        )
        rows[q["question_id"]]["ranking_seconds"] = round(time.perf_counter() - t, 3)
    del embedder, reranker, ranker
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 - torch absent or no GPU
        print(f"  (GPU cache not cleared: {exc})", flush=True)

    writer, llm_identity = None, None
    if not args.skip_llm:
        print(f"[3/3] model answers with {args.llm} (Ollama)", flush=True)
        writer = AnswerWriter(args.llm, base=args.ollama, context=args.context)
        if hasattr(writer.client, "identity"):
            llm_identity = writer.client.identity(
                args.llm
            )  # fails early if the model is not pulled
    service.enable_max(CachedRanker(cache), writer)
    stats = {
        "verified_points": 0,
        "rejected_points": 0,
        "conflicts": 0,
        "unsupported_answers": 0,
        "errors": 0,
    }
    with open(out / "all_results.jsonl", "w", encoding="utf-8") as jsonl:
        for i, q in enumerate(questions, 1):
            qid = q["question_id"]
            t = time.perf_counter()
            r = service.analyze(q["question_en"], DOCS, mode="max")
            rows[qid]["max_seconds_after_ranking"] = round(time.perf_counter() - t, 3)
            rows[qid]["max"] = r
            ans = (
                r["review_supplement"]["model_answer"]
                if r.get("review_supplement")
                else None
            )
            if ans:
                if ans.get("error"):
                    stats["errors"] += 1
                else:
                    stats["verified_points"] += sum(
                        len(d["points"]) for d in ans["documents"]
                    )
                    stats["rejected_points"] += ans["rejected_points"]
                    stats["conflicts"] += len(ans["conflicts"])
                    stats["unsupported_answers"] += sum(
                        not d["supported"] for d in ans["documents"]
                    )
            (out / "reports" / f"{qid}.html").write_text(
                to_html(r["report"]), encoding="utf-8"
            )
            (out / "reports" / f"{qid}.md").write_text(
                to_markdown(r["report"]), encoding="utf-8"
            )
            jsonl.write(json.dumps(rows[qid], ensure_ascii=False) + "\n")
            print(
                f"  {i}/{len(questions)} {qid}: ranking {rows[qid]['ranking_seconds']} s, "
                f"answer {r.get('timing', {}).get('answer_seconds', '-')} s",
                flush=True,
            )

    with open(out / "timings.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "question_id",
                "split",
                "fast_seconds",
                "ranking_seconds",
                "answer_seconds",
                "max_total_seconds",
            ]
        )
        for qid, row in rows.items():
            ans_s = row["max"].get("timing", {}).get("answer_seconds", 0) or 0
            w.writerow(
                [
                    qid,
                    row["split"],
                    row["fast_seconds"],
                    row["ranking_seconds"],
                    ans_s,
                    round(row["ranking_seconds"] + row["max_seconds_after_ranking"], 3),
                ]
            )
    n = len(rows)
    summary = {
        "questions": n,
        "models": {
            "embed": args.embed,
            "rerank": args.rerank,
            "llm": None if args.skip_llm else args.llm,
        },
        "device": args.device,
        "gpu": gpu_name(),
        "python": platform.python_version(),
        "llm_identity": llm_identity,
        "index_build_seconds": round(load_index, 1),
        "mean_fast_seconds": round(
            sum(r["fast_seconds"] for r in rows.values()) / n, 3
        ),
        "mean_ranking_seconds": round(
            sum(r["ranking_seconds"] for r in rows.values()) / n, 3
        ),
        "mean_max_total_seconds": round(
            sum(
                r["ranking_seconds"] + r["max_seconds_after_ranking"]
                for r in rows.values()
            )
            / n,
            3,
        ),
        **stats,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

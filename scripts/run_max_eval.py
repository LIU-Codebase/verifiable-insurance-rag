"""Run the 37 evaluation questions in fast mode and in max-performance mode; collect answers and timings.

Two separate processes are recommended on a 16 GB GPU, so the LLM gets a GPU nothing else is using:

    python scripts/run_max_eval.py --phase rank --device cuda          # fast mode + BGE-M3 / reranker
    python scripts/run_max_eval.py --phase answer --resume              # Qwen answers via Ollama

    python scripts/run_max_eval.py --phase answer --mode hybrid --rankings outputs/max_eval/rankings.json \
        --out outputs/hybrid_eval --resume                              # hybrid: rules first, neural fallback
    python scripts/run_max_eval.py --phase all --device cuda            # both in one process (big GPUs)
    python scripts/run_max_eval.py --phase answer --llm qwen2.5:32b-instruct-q4_K_M --context 16384   # 40-48 GB

--resume skips questions already in all_results.jsonl. A question whose model call keeps failing is recorded with
its error and the run continues. Files are rewritten after every question, so a crash never loses finished work.

Outputs in --out (default outputs/max_eval):
  rankings.json       phase rank: fast-mode timings and neural rankings (input of phase answer)
  all_results.jsonl   one line per question: fast and max results (send this file back for scoring)
  timings.csv         per-question seconds: fast, ranking, answer
  summary.json        totals: verified/rejected quotes, conflicts, unsupported answers, errors, models, GPU
  reports/<id>.html   the max-mode report per question (and .md)
"""

import argparse
import csv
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
from navisio.supplement import provisions

DOCS = ["zurich_impresa_2023", "allianz_impresa_sicura_2026"]


def unit_key(u) -> str:
    return f"{u.seg_id}|{u.number}|{u.order}"


class CachedRanker:
    """Replays saved rankings (unit keys) so the answer phase needs no embedding model."""

    def __init__(self, corpus, rankings: dict):
        self.by_question = {r["question"]: r for r in rankings.values()}
        self.units = {
            d: {unit_key(u): u for u in provisions._units(corpus.documents[d])}
            for d in corpus.documents
        }

    def candidates(self, corpus, doc_ids, question, k=3):
        r = self.by_question[question]
        return {
            d: [self.units[d][key] for key in r["candidates"][d]] for d in doc_ids
        }, r["debug"]


def gpu_name() -> str | None:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 - informational only
        return None


def load_questions(path, only):
    with open(path, encoding="utf-8-sig") as fh:
        questions = list(csv.DictReader(fh))
    return [q for q in questions if not only or q["question_id"] in set(only)]


def phase_rank(args, service, questions, out: Path) -> None:
    doc_ids = [service.corpus.aliases[d] for d in DOCS]
    print(f"[fast] {len(questions)} questions", flush=True)
    service.analyze(questions[0]["question_en"], DOCS)  # warm-up
    rankings = {}
    for q in questions:
        t = time.perf_counter()
        service.analyze(q["question_en"], DOCS)
        rankings[q["question_id"]] = {
            "question": q["question_en"],
            "split": q.get("split"),
            "fast_seconds": round(time.perf_counter() - t, 3),
        }
    print(f"[rank] {args.embed} + {args.rerank} on {args.device}", flush=True)
    t = time.perf_counter()
    embedder = STEmbedder(args.embed, device=args.device)
    reranker = (
        None if args.rerank == "none" else STReranker(args.rerank, device=args.device)
    )
    ranker = NeuralRanker(embedder, reranker, cache_dir=out / "embedding_cache")
    ranker.warm(service.corpus, doc_ids)
    index_seconds = round(time.perf_counter() - t, 1)
    for q in questions:
        t = time.perf_counter()
        cands, debug = ranker.candidates(service.corpus, doc_ids, q["question_en"])
        r = rankings[q["question_id"]]
        r["ranking_seconds"] = round(time.perf_counter() - t, 3)
        r["candidates"] = {
            d: [unit_key(u) for u in units] for d, units in cands.items()
        }
        r["debug"] = debug
    meta = {
        "embed": args.embed,
        "rerank": args.rerank,
        "device": args.device,
        "gpu": gpu_name(),
        "index_build_seconds": index_seconds,
        "corpus_revision": service.corpus.revision,
    }
    (out / "rankings.json").write_text(
        json.dumps({"meta": meta, "questions": rankings}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(
        f"[rank] saved {len(rankings)} rankings to {out / 'rankings.json'}", flush=True
    )


def write_tables(out: Path, meta: dict, llm: str | None, llm_identity) -> dict:
    text = (
        (out / "all_results.jsonl").read_text(encoding="utf-8")
        if (out / "all_results.jsonl").exists()
        else ""
    )
    rows = [json.loads(line) for line in text.splitlines() if line]
    stats = {
        "verified_points": 0,
        "rejected_points": 0,
        "conflicts": 0,
        "unsupported_answers": 0,
        "errors": 0,
    }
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
                "error",
            ]
        )
        for row in rows:
            ans = (row["max"].get("review_supplement") or {}).get("model_answer") or {}
            if ans.get("error"):
                stats["errors"] += 1
            else:
                stats["verified_points"] += sum(
                    len(d["points"]) for d in ans.get("documents", [])
                )
                stats["rejected_points"] += ans.get("rejected_points", 0)
                stats["conflicts"] += len(ans.get("conflicts", []))
                stats["unsupported_answers"] += sum(
                    not d["supported"] for d in ans.get("documents", [])
                )
            w.writerow(
                [
                    row["question_id"],
                    row["split"],
                    row["fast_seconds"],
                    row["ranking_seconds"],
                    ans.get("seconds", 0) or 0,
                    round(row["ranking_seconds"] + row["max_seconds_after_ranking"], 3),
                    ans.get("error", ""),
                ]
            )
    n = max(1, len(rows))
    answered = [
        r
        for r in rows
        if not (
            (r["max"].get("review_supplement") or {}).get("model_answer") or {}
        ).get("error")
    ]
    neural_docs = sum(
        d.get("selection") == "neural"
        for r in rows
        for dal in [
            (
                (r["max"].get("review_supplement") or {}).get("governing_provisions")
                or {}
            )
        ]
        for d in dal.get("documents", [])
    )
    summary = {
        "questions": len(rows),
        "mode": rows[0].get("mode", "max") if rows else None,
        "documents_chosen_by_neural_search": neural_docs,
        **meta,
        "llm": llm,
        "llm_identity": llm_identity,
        "python": platform.python_version(),
        "mean_fast_seconds": round(sum(r["fast_seconds"] for r in rows) / n, 3),
        "mean_ranking_seconds": round(sum(r["ranking_seconds"] for r in rows) / n, 3),
        "mean_max_total_seconds_answered": round(
            sum(r["ranking_seconds"] + r["max_seconds_after_ranking"] for r in answered)
            / max(1, len(answered)),
            3,
        ),
        **stats,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def phase_answer(args, service, questions, out: Path) -> None:
    saved = json.loads(
        Path(args.rankings or out / "rankings.json").read_text(encoding="utf-8")
    )
    rankings, meta = saved["questions"], saved["meta"]
    missing = [q["question_id"] for q in questions if q["question_id"] not in rankings]
    if missing:
        raise SystemExit(f"no ranking for {missing}: run --phase rank first")
    results = out / "all_results.jsonl"
    done = set()
    if args.resume and results.exists():
        done = {
            json.loads(line)["question_id"]
            for line in results.read_text(encoding="utf-8").splitlines()
            if line
        }
    elif results.exists():
        results.unlink()
    writer, llm_identity = None, None
    llm = None if args.skip_llm else args.llm
    if llm:
        writer = AnswerWriter(llm, base=args.ollama, context=args.context)
        if hasattr(writer.client, "identity"):
            llm_identity = writer.client.identity(
                llm
            )  # fails early if the model is not pulled
    service.enable_max(CachedRanker(service.corpus, rankings), writer)
    todo = [q for q in questions if q["question_id"] not in done]
    print(
        f"[answer] {len(todo)} to do, {len(done)} already done, model {llm}", flush=True
    )
    for i, q in enumerate(todo, 1):
        qid, r0 = q["question_id"], rankings[q["question_id"]]
        t = time.perf_counter()
        r = service.analyze(q["question_en"], DOCS, mode=args.mode)
        used_neural = (
            "ranking_seconds" in r["timing"]
        )  # hybrid asks the ranker only when the rules are unsure
        row = {
            "question_id": qid,
            "split": q.get("split"),
            "question": q["question_en"],
            "fast_seconds": r0["fast_seconds"],
            "ranking_seconds": r0["ranking_seconds"] if used_neural else 0.0,
            "max_seconds_after_ranking": round(time.perf_counter() - t, 3),
            "mode": args.mode,
            "max": r,
            "fast": service.analyze(q["question_en"], DOCS),
        }
        (out / "reports" / f"{qid}.html").write_text(
            to_html(r["report"]), encoding="utf-8"
        )
        (out / "reports" / f"{qid}.md").write_text(
            to_markdown(r["report"]), encoding="utf-8"
        )
        with open(results, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_tables(out, meta, llm, llm_identity)
        ans = (r.get("review_supplement") or {}).get("model_answer") or {}
        if ans.get("error"):
            status = f"ERROR after {ans.get('attempts')} attempts: {ans['error'][:120]}"
        else:
            status = f"answer {ans.get('seconds', '-')} s"
        print(f"  {i}/{len(todo)} {qid}: {status}", flush=True)
    print(json.dumps(write_tables(out, meta, llm, llm_identity), indent=2))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--phase", choices=["all", "rank", "answer"], default="all")
    ap.add_argument(
        "--mode", choices=["max", "hybrid"], default="max", help="answer-phase mode"
    )
    ap.add_argument(
        "--rankings", help="rankings.json to reuse (default: <out>/rankings.json)"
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
        "--context",
        type=int,
        default=10240,
        help="LLM context window in tokens (T4: 10240)",
    )
    ap.add_argument(
        "--device", default="cuda", help="cuda or cpu (embedding and reranking)"
    )
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="skip questions already in all_results.jsonl",
    )
    ap.add_argument("--only", nargs="*", help="question ids to run (default: all)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    (out / "reports").mkdir(parents=True, exist_ok=True)
    questions = load_questions(args.questions, args.only)
    service = Service(args.registry)
    if args.phase in ("all", "rank"):
        phase_rank(args, service, questions, out)
    if args.phase in ("all", "answer"):
        phase_answer(args, service, questions, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

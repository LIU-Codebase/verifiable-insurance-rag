"""Run from repository root with python -m experiments.wp3.run OUT."""

import csv
import json
import sys
from pathlib import Path
from time import perf_counter_ns

from navisio.adapter import load_registry
from navisio.batch import read_questions, resolve_documents
from navisio.workflow import analyze

from .scope import supplement


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    corpus = load_registry(Path("data/document_registry.json"))
    questions = read_questions(Path("eval/dev/questions_only.csv"))
    with (out / "timings.csv").open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "question",
                "variant",
                "run",
                "seconds",
                "additional_passages",
                "candidate_facts",
            ]
        )
        for rep in range(4):
            for i, q in enumerate(questions):
                key = q["question_id"]
                for variant in (
                    ("baseline", "trial") if (i + rep) % 2 else ("trial", "baseline")
                ):
                    folder = out / str(rep) / variant / key
                    start = perf_counter_ns()
                    result, _ = analyze(
                        corpus,
                        q["question_en"],
                        resolve_documents(corpus, q["policy_ids"]),
                        14,
                        2,
                        folder,
                    )
                    extra = supplement(corpus, result) if variant == "trial" else None
                    if extra:
                        with (folder / "report.md").open("a") as report:
                            report.write("\n" + extra["markdown"])
                        (folder / "supplement.json").write_text(
                            json.dumps(extra, ensure_ascii=False, indent=2)
                        )
                    seconds = (perf_counter_ns() - start) / 1e9
                    for name in ("facts.json", "evidence.json", "comparisons.json"):
                        if (folder / name).read_bytes() != (
                            Path("outputs/mvp/dec7-demo") / key / name
                        ).read_bytes():
                            raise ValueError(f"Frozen output mismatch: {key}/{name}")
                    writer.writerow(
                        [
                            key,
                            variant,
                            rep,
                            seconds,
                            len(extra["continuations"]) if extra else 0,
                            len(extra["facts"]) if extra else 0,
                        ]
                    )
                    stream.flush()


if __name__ == "__main__":
    run(Path(sys.argv[1]))

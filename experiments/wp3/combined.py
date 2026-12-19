"""Paired warm evaluation. No scoring inputs are used by either variant."""

import csv
import json
import sys
from pathlib import Path
from time import perf_counter_ns

from navisio.adapter import load_registry
from navisio.batch import read_questions, resolve_documents
from navisio.engine import verify
from navisio.workflow import analyze

from .calculations import augment
from .scope import supplement


def append(corpus, result, data, folder):
    calculations = augment(result.query.question, data["contract_facts"])
    scope = supplement(corpus, result)
    if scope:
        (folder / "supplement.json").write_text(
            json.dumps(scope, ensure_ascii=False, indent=2)
        )
    suffix = calculations + ("\n" + scope["markdown"] if scope else "")
    if suffix:
        with (folder / "report.md").open("a") as stream:
            stream.write(suffix)
    return calculations, scope, suffix


def check(corpus, result, folder, calculations, scope, suffix):
    frozen = Path("outputs/mvp/dec7-demo") / folder.name
    for name in ("facts.json", "evidence.json", "comparisons.json"):
        if (folder / name).read_bytes() != (frozen / name).read_bytes():
            raise ValueError(f"Frozen output mismatch: {folder}/{name}")
    # The historical demo also included an optional GPU replay panel.
    # Compare against this run's offline body for the paired report check.
    report = (folder / "report.md").read_bytes()
    if not report.endswith(suffix.encode()):
        raise ValueError(f"Missing appendix: {folder}")
    ledger = {e.evidence_id: e for e in result.evidence}
    for e in ledger.values():
        verify(corpus, e)
    for line in calculations.splitlines():
        if " · " in line:
            for ref in line.rsplit("[", 1)[1].removesuffix("]").split(", "):
                if ledger[ref].doc_id != line.split()[0]:
                    raise ValueError(f"Calculation source mismatch: {ref}")
    if scope:
        for f in scope["facts"]:
            source = ledger[f["governing_evidence_id"]]
            if (
                f["wording"] not in source.quote
                or (f["normalized_value"] or "") not in f["wording"]
                or f["customer_applicability"] != "unknown"
                or f["review_status"] != "needs_review"
            ):
                raise ValueError(f"Unsafe candidate: {f['fact_id']}")


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    corpus = load_registry(Path("data/document_registry.json"))
    questions = read_questions(Path("eval/dev/questions_only.csv"))
    with (out / "timings.csv").open("x") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "question",
                "variant",
                "run",
                "seconds",
                "evidence",
                "calculations",
                "candidates",
                "continuations",
            ]
        )
        for rep in range(4):
            for i, q in enumerate(questions):
                key = q["question_id"]
                bodies = []
                pair = ("frozen", "combined")
                for variant in pair if (rep + i) % 2 else reversed(pair):
                    folder = out / str(rep) / variant / key
                    start = perf_counter_ns()
                    result, data = analyze(
                        corpus,
                        q["question_en"],
                        resolve_documents(corpus, q["policy_ids"]),
                        14,
                        2,
                        folder,
                    )
                    calc, scope, suffix = (
                        append(corpus, result, data, folder)
                        if variant == "combined"
                        else ("", None, "")
                    )
                    elapsed = (perf_counter_ns() - start) / 1e9
                    check(corpus, result, folder, calc, scope, suffix)
                    bodies.append(
                        (folder / "report.md")
                        .read_bytes()
                        .removesuffix(suffix.encode())
                    )
                    if rep:
                        for name in ["report.md"] + (
                            ["supplement.json"] if scope else []
                        ):
                            if (folder / name).read_bytes() != (
                                out / "0" / variant / key / name
                            ).read_bytes():
                                raise ValueError(f"Unstable output: {folder}/{name}")
                    writer.writerow(
                        [
                            key,
                            variant,
                            rep,
                            elapsed,
                            len(result.evidence),
                            sum(" · " in line for line in calc.splitlines()),
                            len(scope["facts"]) if scope else 0,
                            len(scope["continuations"]) if scope else 0,
                        ]
                    )
                    stream.flush()
                if bodies[0] != bodies[1]:
                    raise ValueError(f"Paired report mismatch: {key}")


if __name__ == "__main__":
    run(Path(sys.argv[1]))

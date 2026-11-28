import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from navisio.adapter import load_registry
from navisio.assessment import assess, validate_links
from navisio.batch import read_questions, resolve_documents
from navisio.cli import main
from navisio.engine import Engine

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "eval/dev"
REGISTRY = ROOT / "data/document_registry.json"


@pytest.fixture(scope="module")
def corpus():
    return load_registry(REGISTRY)


@pytest.fixture(scope="module")
def example(corpus):
    question = read_questions(DEV / "questions_only.csv")[0]["question_en"]
    return Engine(corpus, expansion_depth=2).compare(
        question, list(corpus.documents), 14
    )


def test_csv_bom_and_quoted_fields():
    rows = read_questions(DEV / "questions_only.csv")
    assert len(rows) == 10
    assert "€1,200" in rows[4]["question_en"]
    assert len(json.loads(rows[4]["policy_ids"])) == 2


def test_missing_csv_header(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("question_en\nhello\n")
    with pytest.raises(ValueError, match="columns"):
        read_questions(csv_path)


def test_registry_aliases(corpus):
    raw = json.dumps(["zurich_impresa_2023", "allianz_impresa_sicura_2026"])
    assert resolve_documents(corpus, raw) == list(corpus.documents)
    with pytest.raises(ValueError, match="Unknown document"):
        resolve_documents(corpus, '["nonexistent"]')


def test_coverage_requires_requested_concept_and_section(example):
    rubric = json.loads((DEV / "coverage_intents.json").read_text())[
        example.query.question
    ]
    assert assess(example, rubric)["coverage"] == "supported"
    assert (
        assess(example, [dict(rubric[0], section="RCT")])["coverage"] == "unsupported"
    )
    assert (
        assess(example, [*rubric, dict(rubric[0], comparison="other")])["coverage"]
        == "partially_supported"
    )
    assert assess(example, [])["requires_review"]


def test_gaps_distinguish_retrieval_from_extraction(example):
    facet = {"label": "facet", "section": "", "cue": "alluvione", "gaps": []}
    found, absent = assess(example, [facet, dict(facet, cue="unlikelywordhere")])[
        "facets"
    ]
    assert (
        found["candidate_evidence_ids"]
        and "fact extraction failure" in found["missing_capabilities"]
    )
    assert (
        absent["documents_without_evidence_cue"]
        and "retrieval failure" in absent["missing_capabilities"]
    )


def test_batch_verifier_detects_dangling_reference(corpus, example):
    validate_links(corpus, example)
    row = example.comparisons[0]
    side, other = row.products
    row = replace(row, products=(replace(side, condition_evidence=("absent",)), other))
    with pytest.raises(ValueError, match="Invalid reference"):
        validate_links(corpus, replace(example, comparisons=[row]))


def test_batch_verifier_rechecks_quotes(corpus, example):
    evidence = list(example.evidence)
    evidence[0] = replace(evidence[0], quote="changed")
    with pytest.raises(ValueError, match="source verification"):
        validate_links(corpus, replace(example, evidence=evidence))


def test_batch_isolation_artifacts_and_single_cli_parity(tmp_path):
    rows = read_questions(DEV / "questions_only.csv")
    path = tmp_path / "questions.csv"
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            [dict(rows[0], question_id="broken", policy_ids="bad"), rows[0]]
        )
    out = tmp_path / "batch"
    args = [
        "--registry",
        str(REGISTRY),
        "batch",
        "--questions",
        str(path),
        "--out",
        str(out),
        "--intents",
        str(DEV / "coverage_intents.json"),
    ]
    assert main(args) == 1
    with (out / "benchmark_summary.csv").open() as f:
        bad, good = list(csv.DictReader(f))
    assert bad["error"] and bad["coverage"] == "execution_error"
    assert (
        json.loads((out / "broken" / "result.json").read_text())["status"]
        == "execution_error"
    )
    assert good["provenance"] == "verified" and good["coverage"] == "supported"
    assert "broken" in (out / "benchmark_summary.md").read_text()
    folder = out / good["question_id"]
    saved = {f.name: f.read_bytes() for f in folder.iterdir()}
    assert set(saved) == {
        "assessment.json",
        "report.md",
        "result.json",
        "facts.json",
        "evidence.json",
        "comparisons.json",
    }
    assert main(args) == 1
    assert saved == {f.name: f.read_bytes() for f in folder.iterdir()}
    single = tmp_path / "single"
    assert (
        main(
            [
                "--registry",
                str(REGISTRY),
                "compare",
                "--question",
                rows[0]["question_en"],
                "--documents",
                "zurich_impresa_cga",
                "allianz_impresa_sicura_2026",
                "--top-k",
                "14",
                "--expansion-depth",
                "2",
                "--out",
                str(single),
            ]
        )
        == 0
    )
    for name in ("report.md", "facts.json", "evidence.json", "comparisons.json"):
        assert saved[name] == (single / name).read_bytes()

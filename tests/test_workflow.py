import json
from pathlib import Path

from navisio.adapter import load_registry
from navisio.cli import main
from navisio.provider import Completion, Settings
from navisio.workflow import analyze


def test_analysis_cli_offline_artifacts(tmp_path):
    ids = ["zurich_impresa_cga", "allianz_impresa_sicura_2026"]
    assert (
        main(
            [
                "analyze",
                "--documents",
                *ids,
                "--question",
                "Compare premium suspension",
                "--out",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert {p.name for p in tmp_path.iterdir()} == {
        "result.json",
        "facts.json",
        "evidence.json",
        "comparisons.json",
        "report.md",
        "verification.json",
    }
    data = json.loads((tmp_path / "result.json").read_text())
    assert data["contract_facts"] and data["comparisons"]
    assert len(data["verification"]["claims"]) == len(data["contract_facts"])
    assert all(row["verification_status"] for row in data["comparisons"])


def test_failed_model_preserves_rules_ranges_and_verifier_errors(tmp_path):
    class Broken:
        def complete(self, messages, schema, settings):
            if "Review this claim independently" in messages[0]["content"]:
                return Completion("{}", "stop", {})
            raise ValueError("unavailable")

    corpus = load_registry(Path("data/document_registry.json"))
    _, data = analyze(
        corpus,
        "Compare premium suspension",
        list(corpus.documents),
        3,
        1,
        tmp_path,
        "assisted",
        "ollama",
        Settings("mock"),
        provider=Broken(),
    )
    assert (
        data["contract_facts"]
        and not data["model_proposals"]
        and data["extraction"]["unprocessed"]
    )
    assert all(c["verification_error"] for c in data["verification"]["claims"])

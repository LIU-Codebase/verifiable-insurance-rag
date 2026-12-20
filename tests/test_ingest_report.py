"""Adding a document (with a stub of the Parsing pipeline) and rendering the report."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from navisio.adapter import load_registry
from navisio.ingest import IngestError, ingest
from navisio.report import build, to_html, to_markdown
from navisio.service import Service

ROOT = Path(__file__).resolve().parents[1]

STUB_MAIN = r"""
import json, sys
from pathlib import Path
args = sys.argv[1:]
src, out = Path(args[0]), Path(args[args.index("-o") + 1])
fixtures = Path(__file__).parent / "fixtures"
for f in src.glob("*.json"):
    if "broken" in f.stem:
        sys.exit("segmentation failed")
    d = out / f.stem / "segmentation"
    d.mkdir(parents=True)
    (out / f.stem / "document.json").write_text(json.dumps({"doc_id": "upstream-" + f.stem, "state": "safe"}))
    for name in ("segments.json", "chunks.json"):
        rows = json.loads((fixtures / name).read_text())
        for r in rows:
            r["doc_id"] = "upstream-" + f.stem
        (d / name).write_text(json.dumps(rows))
"""


@pytest.fixture
def workspace(tmp_path):
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    shutil.copytree(ROOT / "data" / "fixtures", repo / "data" / "fixtures")
    shutil.copytree(ROOT / "data" / "policies", repo / "data" / "policies")
    registry = repo / "data" / "registry.json"
    shutil.copy(ROOT / "data" / "document_registry.json", registry)
    parsing = tmp_path / "Parsing"
    (parsing / "fixtures").mkdir(parents=True)
    (parsing / "main.py").write_text(STUB_MAIN)
    segs = json.loads((ROOT / "data/fixtures/allianz_segments.json").read_text())[:40]
    keep = {s["id"] for s in segs}
    segs = [{**s, "parent": s["parent"] if s["parent"] in keep else None} for s in segs]
    chunks = [
        c
        for c in json.loads((ROOT / "data/fixtures/allianz_chunks.json").read_text())
        if c["logical_segment_id"] in keep
    ]
    (parsing / "fixtures" / "segments.json").write_text(json.dumps(segs))
    (parsing / "fixtures" / "chunks.json").write_text(json.dumps(chunks))
    return repo, registry, parsing


def test_ingest_registers_a_new_document(workspace, tmp_path):
    repo, registry, parsing = workspace
    src = tmp_path / "new_policy.json"
    src.write_text("{}")
    result = ingest(
        src,
        parsing,
        registry,
        insurer="Opal SpA",
        product="Opal Impresa",
        edition="2026",
        doc_id="opal_impresa_2026",
        python=sys.executable,
    )
    assert result["doc_id"] == "opal_impresa_2026" and result["segments"] == 40
    corpus = load_registry(registry)
    assert set(corpus.documents) == {
        "zurich_impresa_cga",
        "allianz_impresa_sicura_2026",
        "opal_impresa_2026",
    }
    assert (
        repo / "data/upstream/opal_impresa_2026/segmentation/segments.json"
    ).exists()


def test_failed_ingest_leaves_registry_unchanged(workspace, tmp_path):
    _, registry, parsing = workspace
    before = registry.read_text()
    src = tmp_path / "broken.json"
    src.write_text("{}")
    with pytest.raises(IngestError):
        ingest(
            src,
            parsing,
            registry,
            insurer="X",
            product="Y",
            edition="Z",
            python=sys.executable,
        )
    assert registry.read_text() == before


def test_report_has_summary_and_side_by_side_tables():
    result = Service(ROOT / "data" / "document_registry.json").analyze(
        "If snow makes the roof collapse, are we covered?",
        ["zurich_impresa_2023", "allianz_impresa_sicura_2026"],
    )
    report = result["report"]
    assert report == build(result) and len(report["summary"]) >= 2
    table = report["provisions_table"]
    assert (
        len(table["columns"]) == 3
        and table["rows"][0][0] == "Status in the general terms"
    )
    assert "Optional" in table["rows"][0][1] and "Excluded" in table["rows"][0][2]
    md, page = to_markdown(report), to_html(report)
    assert "| Status in the general terms |" in md
    assert (
        page.startswith("<!DOCTYPE html>")
        and "<table>" in page
        and "<script" not in page
    )


def test_report_escapes_html():
    fake = {
        "question": "<script>alert(1)</script>",
        "documents": [],
        "comparisons": [],
        "facts": [],
        "evidence": [],
        "limitations": [],
        "review_supplement": None,
    }
    page = to_html(build(fake))
    assert "<script>" not in page and "&lt;script&gt;" in page

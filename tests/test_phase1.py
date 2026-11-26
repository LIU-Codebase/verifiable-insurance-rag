import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from navisio.adapter import DataError, load_registry
from navisio.cli import main
from navisio.engine import Engine, verify

ROOT = Path(__file__).resolve().parents[1]


def put(path, value):
    path.write_text(json.dumps(value), encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@pytest.fixture
def registry(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    entries = []
    for doc in ("alpha", "beta", "gamma"):
        segments = []
        chunks = []
        for i, (heading, text) in enumerate(
            [
                ("RCT", "Danni a terzi durante la fiera."),
                ("RCP", "R.C.T. citata per distinguere i prodotti."),
                (
                    "Furto > Termine",
                    "La denuncia è richiesta solo se la garanzia è richiamata.",
                ),
            ],
            start=1,
        ):
            base = {
                "doc_id": doc,
                "text": text,
                "pages": [i],
                "source_block_ids": [f"b{i}"],
            }
            segments.append(
                dict(
                    **base,
                    id=f"s{i}",
                    parent=None if i == 1 else "s1",
                    provenance=[{"block_id": f"b{i}", "prov": [{"page": i}]}],
                )
            )
            chunks.append(
                dict(
                    **base,
                    chunk_id=f"c{i}",
                    logical_segment_id=f"s{i}",
                    heading_path=heading,
                )
            )
        entry = {"doc_id": doc, "edition": "1", "insurer": doc, "product": doc}
        for kind, rows in [("chunks", chunks), ("segments", segments)]:
            filename = f"{doc}-{kind}.json"
            put(data / filename, rows)
            entry[kind] = "data/" + filename
        entries.append(entry)
    path = data / "registry.json"
    put(path, {"registry_version": "1.0", "documents": entries})
    return path


@pytest.mark.parametrize(
    ("kind", "patch", "reason"),
    [
        ("chunks", {"doc_id": "foreign"}, "doc_id"),
        ("chunks", {"chunk_id": "c2"}, "duplicate chunk"),
        ("segments", {"id": "s2"}, "duplicate segment"),
        ("chunks", {"logical_segment_id": "missing"}, "logical_segment_id"),
        ("chunks", {"source_block_ids": ["wrong"]}, "blocks outside"),
        ("chunks", {"pages": [2]}, "pages outside"),
        ("chunks", {"pages": [False]}, "physical pages"),
        ("segments", {"pages": [0]}, "physical pages"),
        ("segments", {"parent": "missing"}, "unknown parent"),
        ("segments", {"parent": "s2"}, "cyclic"),
        (
            "segments",
            {"provenance": [{"block_id": "b1", "prov": [{"page": 2}]}]},
            "provenance page",
        ),
        ("chunks", {"text": ""}, "text"),
    ],
)
def test_invalid_export(registry, kind, patch, reason):
    file = registry.parent / f"alpha-{kind}.json"
    rows = read(file)
    rows[0].update(patch)
    put(file, rows)
    with pytest.raises(DataError, match=reason):
        load_registry(registry)


def test_missing_block_locations_warn_and_revision_changes(registry):
    original = load_registry(registry)
    file = registry.parent / "alpha-segments.json"
    rows = read(file)
    rows[0].pop("provenance")
    put(file, rows)
    modified = load_registry(registry)
    assert modified.revision != original.revision
    assert "no block provenance" in modified.warnings[0]


@pytest.mark.parametrize("question", ["theft notification", "denuncia di furto"])
def test_scoped_ranking_and_citations(registry, question):
    corpus = load_registry(registry)
    engine = Engine(corpus)
    result = engine.compare(question, ["beta", "alpha"], 1)
    assert (
        result.side_by_side
        == engine.compare(question, ["beta", "alpha"], 1).side_by_side
    )
    assert [item.doc_id for item in result.side_by_side] == ["beta", "alpha"]
    assert len({e.evidence_id for e in result.evidence}) == 2
    for item, ev, audit in zip(
        result.side_by_side, result.evidence, result.audit, strict=True
    ):
        assert ev.doc_id == item.doc_id and ev.logical_segment_id == "s3"
        assert (
            ev.pages == (3,)
            and ev.quote == corpus.documents[item.doc_id].chunks["c3"].text
        )
        assert item.candidates[0].evidence_id == ev.evidence_id == audit.evidence_id
        assert item.coverage == "not_established" and not item.facts
        assert (
            audit.provenance == "provenance_verified"
            and audit.semantic_support == "not_checked"
        )


@pytest.mark.parametrize(
    "change",
    [
        {"quote": "fabricated"},
        {"chunk_id": "unknown"},
        {"pages": (9,)},
        {"logical_segment_id": "s2"},
        {"end": 999},
        {"evidence_id": "unknown"},
    ],
)
def test_tampered_evidence(registry, change):
    corpus = load_registry(registry)
    ev = Engine(corpus).compare("theft", ["alpha", "beta"]).evidence[0]
    with pytest.raises(DataError):
        verify(corpus, replace(ev, **change))


def test_liability_sections(registry):
    result = Engine(load_registry(registry)).compare("r.c.t.", ["alpha", "beta"])
    assert result.query.sections == ("RCT",)
    assert {e.heading_path for e in result.evidence} == {"RCT"}


def test_no_hits(registry):
    result = Engine(load_registry(registry)).compare("quasar", ["alpha", "beta"])
    assert not result.evidence and not result.audit and result.status == "needs_review"
    assert all(x.status == "insufficient_evidence" for x in result.side_by_side)


@pytest.mark.parametrize(
    ("question", "docs", "k"),
    [
        ("", ["alpha", "beta"], 1),
        ("term", ["alpha"], 1),
        ("term", ["alpha", "alpha"], 1),
        ("term", ["alpha", "beta"], 0),
        ("term", ["alpha", "missing"], 3),
    ],
)
def test_invalid_requests(registry, question, docs, k):
    with pytest.raises(ValueError):
        Engine(load_registry(registry)).compare(question, docs, k)


def test_cli_errors(registry, capsys):
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--registry",
                str(registry),
                "retrieve",
                "--question",
                "test",
                "--documents",
                "alpha",
                "other",
            ]
        )
    assert exc.value.code == 2
    assert "Unknown documents" in capsys.readouterr().err


def test_real_cli_and_independent_quote_resolution(tmp_path, capsys):
    registry = ROOT / "data/document_registry.json"
    manifest = read(registry)
    ids = [d["doc_id"] for d in manifest["documents"]]
    with (ROOT / "eval/dev/questions_only.csv").open(encoding="utf-8-sig") as f:
        question = next(
            row["question_en"]
            for row in csv.DictReader(f)
            if row["question_id"] == "BIZ-DEV-01"
        )
    args = ["--registry", str(registry)]
    assert main([*args, "validate"]) == 0
    assert set(json.loads(capsys.readouterr().out)["documents"]) == set(ids)
    common = ["--question", question, "--documents", *ids, "--top-k", "2"]
    assert main([*args, "retrieve", *common]) == 0
    retrieval = json.loads(capsys.readouterr().out)
    assert main([*args, "compare", *common, "--out", str(tmp_path)]) == 0
    result = read(tmp_path / "result.json")
    ledger = read(tmp_path / "evidence.json")
    assert result["evidence"] == ledger["evidence"] == retrieval["evidence"]
    assert len(ledger["evidence"]) == len(ids) * 2
    for doc in manifest["documents"]:
        chunks = {c["chunk_id"]: c for c in read(ROOT / doc["chunks"])}
        segments = {s["id"] for s in read(ROOT / doc["segments"])}
        for ev in (e for e in ledger["evidence"] if e["doc_id"] == doc["doc_id"]):
            c = chunks[ev["chunk_id"]]
            assert c["text"][ev["start"] : ev["end"]] == ev["quote"]
            assert ev["logical_segment_id"] == c["logical_segment_id"] in segments
            assert ev["pages"] == c["pages"]
    assert "Review required" in (tmp_path / "report.md").read_text()


def test_new_snapshot_reindexes_changed_chunks(registry):
    from navisio.retrieval import LexicalRetriever

    retriever = LexicalRetriever()
    old = Engine(load_registry(registry), retriever)
    assert not old.compare("quasar", ["alpha", "beta"]).evidence
    file = registry.parent / "alpha-chunks.json"
    rows = read(file)
    rows[0]["text"] = "Quasar"
    put(file, rows)
    new = Engine(load_registry(registry), retriever)
    result = new.compare("quasar", ["alpha", "beta"])
    assert [ev.doc_id for ev in result.evidence] == ["alpha"]
    assert not old.compare("quasar", ["alpha", "beta"]).evidence

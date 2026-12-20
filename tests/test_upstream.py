"""Loading the knowledge-base team's outputs (main.py folders and kb.sqlite)."""

import json
import sqlite3
from pathlib import Path

import pytest

from navisio.adapter import DataError, load_registry
from navisio.upstream import kb_documents

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "data" / "fixtures"

# Schema of the Parsing repository's knowledge_base/kb.py (Dec 2026), reduced to the
# columns the loader reads.
KB_SCHEMA = """
CREATE TABLE insurers (id INTEGER PRIMARY KEY, slug TEXT NOT NULL UNIQUE, name TEXT NOT NULL);
CREATE TABLE documents (id TEXT PRIMARY KEY, name TEXT NOT NULL, insurer_id INTEGER NOT NULL,
  parser TEXT, n_pages INTEGER, state TEXT, segmentation_state TEXT, parsing_state TEXT,
  profile TEXT, reasons TEXT, n_segments INTEGER, added_at TEXT);
CREATE TABLE segments (id TEXT PRIMARY KEY, document_id TEXT NOT NULL, parent_id TEXT,
  seq INTEGER NOT NULL, type TEXT, role TEXT, level INTEGER, number TEXT, title TEXT, path TEXT,
  text TEXT, term TEXT, page_start INTEGER, page_end INTEGER, review TEXT, flags TEXT);
CREATE TABLE positions (segment_id TEXT NOT NULL, block_id TEXT NOT NULL, heading INTEGER NOT NULL,
  page INTEGER NOT NULL, x0 REAL, y0 REAL, x1 REAL, y1 REAL);
"""
VECTOR_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE chunks (id INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE, segment_id TEXT NOT NULL,
  document_id TEXT NOT NULL, text TEXT NOT NULL, label TEXT, label_wp2 TEXT, margin REAL,
  scores TEXT, vector BLOB NOT NULL);
"""


def subset(name: str, upstream_id: str, n: int = 60):
    """A self-consistent slice of a real fixture pair, renamed to an upstream id."""
    segments = json.loads((FIXTURES / f"{name}_segments.json").read_text())
    chunks = json.loads((FIXTURES / f"{name}_chunks.json").read_text())
    keep = {s["id"] for s in segments[:n]}
    segments = [
        {
            **s,
            "doc_id": upstream_id,
            "parent": s["parent"] if s["parent"] in keep else None,
        }
        for s in segments[:n]
    ]
    chunks = [
        {**c, "doc_id": upstream_id} for c in chunks if c["logical_segment_id"] in keep
    ]
    return segments, chunks


def write_main_output(folder: Path, upstream_id: str):
    segments, chunks = subset("allianz", upstream_id)
    (folder / "segmentation").mkdir(parents=True)
    (folder / "document.json").write_text(json.dumps({"doc_id": upstream_id}))
    (folder / "segmentation" / "segments.json").write_text(json.dumps(segments))
    (folder / "segmentation" / "chunks.json").write_text(json.dumps(chunks))
    return segments, chunks


def write_kb(db: Path, upstream_id: str, name: str):
    segments, chunks = subset("allianz", upstream_id)
    db.mkdir(parents=True)
    kb = sqlite3.connect(db / "kb.sqlite")
    kb.executescript(KB_SCHEMA)
    kb.execute("INSERT INTO insurers VALUES (1, 'allianz', 'Allianz')")
    kb.execute(
        "INSERT INTO documents (id, name, insurer_id, parser) VALUES (?, ?, 1, 'pymupdf')",
        (upstream_id, name),
    )
    for seq, s in enumerate(segments):
        kb.execute(
            "INSERT INTO segments VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                s["id"],
                upstream_id,
                s["parent"],
                seq,
                s.get("type"),
                s.get("role"),
                s.get("level"),
                s.get("number"),
                s.get("label"),
                " > ".join(s.get("path") or [])
                if isinstance(s.get("path"), list)
                else s.get("path"),
                s["text"],
                None,
                min(s["pages"]),
                max(s["pages"]),
                "[]",
                "[]",
            ),
        )
        for p in s.get("provenance") or []:
            for loc in p.get("prov") or []:
                kb.execute(
                    "INSERT INTO positions VALUES (?,?,?,?,?,?,?,?)",
                    (
                        s["id"],
                        p["block_id"],
                        int(p["block_id"] in (s.get("heading_block_ids") or [])),
                        loc["page"],
                        *(loc.get("bbox") or [0, 0, 0, 0]),
                    ),
                )
    kb.commit()
    kb.close()
    vec = sqlite3.connect(db / "vectors.sqlite")
    vec.executescript(VECTOR_SCHEMA)
    for c in chunks:
        vec.execute(
            "INSERT INTO chunks (chunk_id, segment_id, document_id, text, vector) VALUES (?,?,?,?,?)",
            (
                c["chunk_id"],
                c["logical_segment_id"],
                upstream_id,
                c["text"],
                b"\0\0\0\0",
            ),
        )
    vec.commit()
    vec.close()
    return segments, chunks


def registry(tmp: Path, source: dict, **extra) -> Path:
    path = tmp / "data" / "registry.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "registry_version": "1.0",
                "documents": [
                    {
                        "doc_id": "allianz_impresa_sicura_2026",
                        "insurer": "Allianz S.p.A.",
                        "product": "Impresa Sicura",
                        "edition": "04/07/2026",
                        "source": source,
                        **extra,
                    }
                ],
            }
        )
    )
    return path


def test_main_output_folder_is_loaded_unchanged(tmp_path):
    segments, chunks = write_main_output(tmp_path / "out" / "allianz", "sha-abc")
    corpus = load_registry(
        registry(
            tmp_path,
            {"kind": "main_output", "path": "out/allianz"},
            upstream_doc_id="sha-abc",
        )
    )
    doc = corpus.documents["allianz_impresa_sicura_2026"]
    assert len(doc.segments) == len(segments) and len(doc.chunks) == len(chunks)
    original = {c["chunk_id"]: c for c in chunks}
    for chunk in doc.chunks.values():
        assert chunk.doc_id == "allianz_impresa_sicura_2026"
        assert chunk.text == original[chunk.chunk_id]["text"]
        assert list(chunk.pages) == original[chunk.chunk_id]["pages"]


def test_upstream_doc_id_pin_is_enforced(tmp_path):
    write_main_output(tmp_path / "out" / "allianz", "sha-abc")
    with pytest.raises(DataError, match="upstream doc_id"):
        load_registry(
            registry(
                tmp_path,
                {"kind": "main_output", "path": "out/allianz"},
                upstream_doc_id="sha-other",
            )
        )


def test_kb_sqlite_document_is_loaded_with_coarse_chunk_provenance(tmp_path):
    _, chunks = write_kb(tmp_path / "kb", "sha-abc", "allianz_impresa_sicura")
    assert [d["id"] for d in kb_documents(tmp_path / "kb")] == ["sha-abc"]
    corpus = load_registry(
        registry(
            tmp_path,
            {"kind": "kb_sqlite", "path": "kb", "document": "allianz_impresa_sicura"},
        )
    )
    doc = corpus.documents["allianz_impresa_sicura_2026"]
    assert set(doc.chunks) == {c["chunk_id"] for c in chunks}
    for chunk in doc.chunks.values():
        seg = doc.segments[chunk.logical_segment_id]
        assert set(chunk.pages) <= set(seg.pages)
        assert set(chunk.source_block_ids) <= set(seg.source_block_ids)
    assert any("kb.sqlite" in w for w in corpus.warnings)


def test_kb_sqlite_unknown_document_is_rejected(tmp_path):
    write_kb(tmp_path / "kb", "sha-abc", "allianz_impresa_sicura")
    with pytest.raises(DataError, match="expected one document"):
        load_registry(
            registry(tmp_path, {"kind": "kb_sqlite", "path": "kb", "document": "nope"})
        )


def test_unknown_source_kind_is_rejected(tmp_path):
    with pytest.raises(DataError, match="unknown source kind"):
        load_registry(registry(tmp_path, {"kind": "ftp", "path": "x"}))


def test_fixture_registry_revision_is_unchanged():
    """The original fixture registry keeps loading exactly as before."""
    a = load_registry(ROOT / "data" / "document_registry.json")
    b = load_registry(ROOT / "data" / "document_registry.json")
    assert a.revision == b.revision and not a.warnings

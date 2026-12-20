"""Read segment and chunk rows from the knowledge-base team's pipeline.

Two sources are supported, both produced by the Parsing repository (``main.py``):

* ``main_output``: one document folder written by ``main.py`` (``<out>/<name>/``),
  holding ``document.json`` and ``segmentation/{segments,chunks}.json``.  The rows
  are read unchanged, so chunk-level provenance is preserved exactly.
* ``kb_sqlite``: the knowledge-base folder holding ``kb.sqlite`` and
  ``vectors.sqlite``.  The database keeps block positions per segment but not per
  chunk, so each chunk inherits its segment's pages and blocks.  The loader
  reports this coarsening as a warning.

Both functions return plain rows in the upstream JSON contract
(``docs/UPSTREAM_FORMAT.md``), so ``adapter.load_registry`` validates them with
the same checks as the original fixtures.
"""

import json
import sqlite3
from pathlib import Path


class UpstreamError(ValueError):
    pass


def _read_json(path: Path):
    try:
        return path.read_bytes(), json.loads(path.read_bytes())
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise UpstreamError(f"{path}: {exc}") from exc


def main_output_rows(folder: Path) -> tuple[str, list, list, list[bytes]]:
    """Return (upstream doc_id, segments, chunks, raw bytes read) for a main.py folder."""
    folder = Path(folder)
    raw = []
    segments_path = folder / "segmentation" / "segments.json"
    chunks_path = folder / "segmentation" / "chunks.json"
    doc_id = None
    document = folder / "document.json"
    if document.exists():
        data, meta = _read_json(document)
        raw.append(data)
        doc_id = meta.get("doc_id")
    data, segments = _read_json(segments_path)
    raw.append(data)
    data, chunks = _read_json(chunks_path)
    raw.append(data)
    if not isinstance(segments, list) or not isinstance(chunks, list):
        raise UpstreamError(f"{folder}: segments.json and chunks.json must be arrays")
    if doc_id is None and segments and isinstance(segments[0], dict):
        doc_id = segments[0].get("doc_id")
    if not isinstance(doc_id, str) or not doc_id:
        raise UpstreamError(f"{folder}: cannot determine the upstream doc_id")
    return doc_id, segments, chunks, raw


def _connect(path: Path) -> sqlite3.Connection:
    if not path.exists():
        raise UpstreamError(f"{path}: knowledge-base file not found")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def kb_documents(db_dir: Path) -> list[dict]:
    """List the documents stored in a knowledge-base folder."""
    with _connect(Path(db_dir) / "kb.sqlite") as con:
        rows = con.execute(
            "SELECT d.id, d.name, d.parser, d.n_pages, d.state, i.slug AS insurer"
            " FROM documents d JOIN insurers i ON i.id = d.insurer_id ORDER BY d.name"
        ).fetchall()
    return [dict(r) for r in rows]


def kb_sqlite_rows(db_dir: Path, document: str) -> tuple[str, list, list, list[str]]:
    """Return (upstream doc_id, segments, chunks, warnings) for one KB document.

    ``document`` is the KB document id (the parser's doc_id) or its name.
    """
    db_dir = Path(db_dir)
    warnings = []
    with _connect(db_dir / "kb.sqlite") as con:
        found = con.execute(
            "SELECT id FROM documents WHERE id = ? OR name = ?", (document, document)
        ).fetchall()
        if len(found) != 1:
            raise UpstreamError(
                f"{db_dir}: expected one document named {document!r}, found {len(found)}"
            )
        doc_id = found[0]["id"]
        seg_rows = con.execute(
            "SELECT * FROM segments WHERE document_id = ? ORDER BY seq", (doc_id,)
        ).fetchall()
        pos_rows = con.execute(
            "SELECT p.* FROM positions p JOIN segments s ON s.id = p.segment_id"
            " WHERE s.document_id = ? ORDER BY s.seq, p.rowid",
            (doc_id,),
        ).fetchall()
    positions: dict[str, list] = {}
    for p in pos_rows:
        positions.setdefault(p["segment_id"], []).append(p)
    segments = []
    for s in seg_rows:
        pos = positions.get(s["id"], [])
        provenance: dict[str, list] = {}
        for p in pos:
            provenance.setdefault(p["block_id"], []).append(
                {"page": p["page"], "bbox": [p["x0"], p["y0"], p["x1"], p["y1"]]}
            )
        pages = sorted({p["page"] for p in pos}) or sorted(
            {x for x in (s["page_start"], s["page_end"]) if x}
        )
        if pages and s["page_start"] and s["page_end"]:
            pages = sorted(set(pages) | set(range(s["page_start"], s["page_end"] + 1)))
        segments.append(
            {
                "id": s["id"],
                "doc_id": doc_id,
                "type": s["type"],
                "role": s["role"] or "",
                "level": s["level"],
                "parent": s["parent_id"],
                "number": s["number"],
                "label": s["title"],
                "path": s["path"],
                "text": s["text"] or "",
                "pages": pages,
                "page": pages[0] if pages else None,
                "page_end": pages[-1] if pages else None,
                "source_block_ids": [
                    b
                    for b in dict.fromkeys(
                        p["block_id"] for p in pos if not p["heading"]
                    )
                ],
                "heading_block_ids": [
                    b for b in dict.fromkeys(p["block_id"] for p in pos if p["heading"])
                ],
                "provenance": [
                    {"block_id": b, "prov": prov} for b, prov in provenance.items()
                ],
                "review": json.loads(s["review"] or "[]"),
                "flags": json.loads(s["flags"] or "[]"),
            }
        )
    by_id = {s["id"]: s for s in segments}
    with _connect(db_dir / "vectors.sqlite") as con:
        chunk_rows = con.execute(
            "SELECT chunk_id, segment_id, text FROM chunks WHERE document_id = ? ORDER BY id",
            (doc_id,),
        ).fetchall()
    chunks = []
    for c in chunk_rows:
        seg = by_id.get(c["segment_id"])
        if seg is None:
            raise UpstreamError(f"{db_dir}: chunk {c['chunk_id']} has no segment")
        blocks = seg["source_block_ids"] or seg["heading_block_ids"]
        chunks.append(
            {
                "chunk_id": c["chunk_id"],
                "logical_segment_id": seg["id"],
                "doc_id": doc_id,
                "type": seg["type"],
                "heading_path": seg["path"] or "",
                "text": c["text"],
                "pages": seg["pages"],
                "source_block_ids": blocks,
            }
        )
    # Chunk blocks must be a subset of the segment's blocks in the WP3 contract.
    for seg in segments:
        if not seg["source_block_ids"]:
            seg["source_block_ids"] = list(seg["heading_block_ids"])
    if chunks:
        warnings.append(
            f"{doc_id}: loaded from kb.sqlite; chunk pages and blocks are taken from"
            " the whole segment (the database stores positions per segment only)"
        )
    return doc_id, segments, chunks, warnings


def drop_empty_containers(
    segments: list, chunks: list, doc_id: str
) -> tuple[list, list[str]]:
    """Remove structural segments with no text, blocks, pages or chunks; re-parent their children.

    The pipeline can emit an empty grouping node (e.g. a ``preamble`` group). Pages are never invented:
    the node is dropped and its children move up one level.
    """
    used = {c.get("logical_segment_id") for c in chunks if isinstance(c, dict)}
    empty = {
        s["id"]: s.get("parent")
        for s in segments
        if isinstance(s, dict)
        and not s.get("pages")
        and not (s.get("text") or "").strip()
        and not s.get("source_block_ids")
        and s.get("id") not in used
    }
    if not empty:
        return segments, []

    def up(parent):
        while parent in empty:
            parent = empty[parent]
        return parent

    kept = [
        {**s, "parent": up(s.get("parent"))}
        for s in segments
        if s.get("id") not in empty
    ]
    return kept, [
        f"{doc_id}: dropped {len(empty)} empty structural segment(s) without pages: {sorted(empty)[:5]}"
    ]

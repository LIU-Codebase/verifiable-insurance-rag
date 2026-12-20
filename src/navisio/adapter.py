"""Read and validate one snapshot of the registry and its fixture pairs."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from . import upstream
from .models import Chunk, Document, Segment


class DataError(ValueError):
    pass


@dataclass
class Corpus:
    documents: dict[str, Document]
    revision: str
    warnings: list[str]
    aliases: dict[str, str] = field(default_factory=dict)


def records(value: object, where: str) -> Iterator[tuple[dict, str]]:
    if not isinstance(value, list):
        raise DataError(f"{where}: expected an array")
    for i, row in enumerate(value):
        if not isinstance(row, dict):
            raise DataError(f"{where}[{i}]: expected an object")
        yield row, f"{where}[{i}]"


def string(row: dict, key: str, where: str, *, allow_empty: bool = False) -> str:
    value = row.get(key)
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        raise DataError(f"{where}: invalid or missing {key}")
    return value


def pages(row: dict, where: str) -> tuple[int, ...]:
    values = row.get("pages")
    if (
        not isinstance(values, list)
        or not values
        or any(type(p) is not int or p < 1 for p in values)
    ):
        raise DataError(f"{where}: expected positive physical pages")
    return tuple(values)


def blocks(row: dict, where: str) -> tuple[str, ...]:
    values = row.get("source_block_ids")
    if not isinstance(values, list) or any(
        not isinstance(b, str) or not b for b in values
    ):
        raise DataError(f"{where}: invalid source_block_ids")
    return tuple(values)


def validate_provenance(
    row: dict, segment: Segment, where: str, warnings: list[str]
) -> None:
    provenance = row.get("provenance")
    if provenance is None or provenance == []:
        warnings.append(f"{where}: no block provenance for {segment.id}")
        return
    located_blocks = set()
    located_pages = set()
    for block, location in records(provenance, where + ".provenance"):
        block_id = string(block, "block_id", location)
        if block.get("prov") is None or block["prov"] == []:
            warnings.append(f"{location}: no block locations")
            continue
        for ref, loc in records(block["prov"], location + ".prov"):
            page = ref.get("page")
            if type(page) is not int or page not in segment.pages:
                raise DataError(f"{loc}: provenance page outside segment pages")
            located_blocks.add(block_id)
            located_pages.add(page)
    if (
        set(segment.source_block_ids) - located_blocks
        or set(segment.pages) - located_pages
    ):
        warnings.append(f"{where}: incomplete block/page provenance for {segment.id}")


def upstream_rows(
    entry: dict, where: str, registry: Path, digest, warnings
) -> dict | None:
    """Rows from a knowledge-base pipeline source, or None for fixture files.

    A registry entry may replace ``segments``/``chunks`` with ``source``:
    ``{"kind": "main_output", "path": "<main.py document folder>"}`` or
    ``{"kind": "kb_sqlite", "path": "<knowledge-base folder>", "document": "<id or name>"}``.
    Relative paths resolve like fixture paths (against the registry's parent folder).
    ``upstream_doc_id`` may pin the expected upstream identifier.
    """
    source = entry.get("source")
    if source is None:
        return None
    if not isinstance(source, dict):
        raise DataError(f"{where}: source must be an object")
    kind = source.get("kind")
    base = Path(string(source, "path", where + ".source"))
    base = base if base.is_absolute() else registry.parent.parent / base
    try:
        if kind == "main_output":
            upstream_id, segments, chunks, raw = upstream.main_output_rows(base)
            for data in raw:
                digest.update(hashlib.sha256(data).digest())
        elif kind == "kb_sqlite":
            upstream_id, segments, chunks, notes = upstream.kb_sqlite_rows(
                base, string(source, "document", where + ".source")
            )
            warnings.extend(notes)
            digest.update(
                hashlib.sha256(
                    json.dumps([segments, chunks], sort_keys=True).encode()
                ).digest()
            )
        else:
            raise DataError(f"{where}: unknown source kind {kind!r}")
    except upstream.UpstreamError as exc:
        raise DataError(str(exc)) from exc
    segments, notes = upstream.drop_empty_containers(segments, chunks, upstream_id)
    warnings.extend(notes)
    expected = entry.get("upstream_doc_id")
    if expected is not None and expected != upstream_id:
        raise DataError(f"{where}: upstream doc_id {upstream_id} != {expected}")
    return {"upstream_id": upstream_id, "segments": segments, "chunks": chunks}


def load_registry(path: Path) -> Corpus:
    path = Path(path).resolve()
    digest = hashlib.sha256()
    warnings = []

    def read(file: Path):
        try:
            data = file.read_bytes()
            digest.update(hashlib.sha256(data).digest())
            return json.loads(data)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise DataError(f"{file}: {exc}") from exc

    registry = read(path)
    if not isinstance(registry, dict) or registry.get("registry_version") != "1.0":
        raise DataError(f"{path}: expected registry_version 1.0")
    documents = {}
    aliases = {}
    for entry, where in records(registry.get("documents"), str(path)):
        doc_id, insurer, product, edition = (
            string(entry, key, where)
            for key in ("doc_id", "insurer", "product", "edition")
        )
        names = entry.get("aliases", [])
        if not isinstance(names, list) or any(
            not isinstance(x, str) or not x.strip() for x in names
        ):
            raise DataError(f"{where}: invalid document aliases")
        for name in (doc_id, *names):
            if name in aliases:
                raise DataError(f"{where}: duplicate document ID or alias {name}")
            aliases[name] = doc_id
        doc = Document(doc_id, insurer, product, edition, {}, {})
        documents[doc_id] = doc
        loaded = upstream_rows(entry, where, path, digest, warnings)
        for kind in ("segments", "chunks"):
            if loaded is None:
                file = path.parent.parent / string(entry, kind, where)
                rows = read(file)
            else:
                file = Path(f"{where}.source.{kind}")
                rows = loaded[kind]
            for row, loc in records(rows, str(file)):
                if loaded is not None and row.get("doc_id") == loaded["upstream_id"]:
                    row = {**row, "doc_id": doc_id}
                if row.get("doc_id") != doc_id:
                    raise DataError(f"{loc}: expected doc_id {doc_id}")
                physical_pages = pages(row, loc)
                block_ids = blocks(row, loc)
                if kind == "segments":
                    sid = string(row, "id", loc)
                    parent = row.get("parent")
                    if parent is not None and not isinstance(parent, str):
                        raise DataError(f"{loc}: invalid parent")
                    segment = Segment(
                        sid,
                        doc_id,
                        parent,
                        string(row, "role", loc, allow_empty=True)
                        if "role" in row
                        else "",
                        string(row, "text", loc, allow_empty=True),
                        physical_pages,
                        block_ids,
                        string(row, "number", loc) if row.get("number") else None,
                    )
                    if sid in doc.segments:
                        raise DataError(f"{loc}: duplicate segment {sid}")
                    validate_provenance(row, segment, loc, warnings)
                    doc.segments[sid] = segment
                else:
                    cid = string(row, "chunk_id", loc)
                    sid = string(row, "logical_segment_id", loc)
                    if sid not in doc.segments:
                        raise DataError(f"{loc}: unknown logical_segment_id {sid}")
                    if cid in doc.chunks:
                        raise DataError(f"{loc}: duplicate chunk {cid}")
                    segment = doc.segments[sid]
                    if not set(physical_pages).issubset(segment.pages):
                        raise DataError(f"{loc}: chunk pages outside segment {sid}")
                    if not set(block_ids).issubset(segment.source_block_ids):
                        raise DataError(f"{loc}: chunk blocks outside segment {sid}")
                    if not block_ids:
                        warnings.append(f"{loc}: no chunk source blocks")
                    doc.chunks[cid] = Chunk(
                        cid,
                        sid,
                        doc_id,
                        string(row, "heading_path", loc, allow_empty=True),
                        string(row, "text", loc),
                        physical_pages,
                        block_ids,
                    )
            if not getattr(doc, kind):
                raise DataError(f"{file}: no {kind}")
        for seg in doc.segments.values():
            if seg.parent is not None and seg.parent not in doc.segments:
                raise DataError(f"{doc_id}/{seg.id}: unknown parent {seg.parent}")
        checked = set()
        for sid in doc.segments:
            chain = set()
            current = sid
            while current is not None and current not in checked:
                if current in chain:
                    raise DataError(f"{doc_id}/{current}: cyclic segment parent")
                chain.add(current)
                current = doc.segments[current].parent
            checked.update(chain)
    if not documents:
        raise DataError(f"{path}: no documents")
    return Corpus(documents, digest.hexdigest(), warnings, aliases)

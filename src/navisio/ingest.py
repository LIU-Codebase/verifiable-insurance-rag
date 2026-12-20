"""Add a new policy document: PDF (or parser JSON) -> knowledge-base pipeline -> registry.

    .venv/bin/navisio-ingest path/to/policy.pdf --parsing ../Parsing \\
        --insurer "Generali Italia" --product "Immagina Adesso Casa" --edition "28.06.2025"

Steps
1. Run the knowledge-base team's pipeline (LIU-Codebase/Parsing) on the input:
   - ``.json`` parser output: ``main.py`` (segmentation + embeddings) directly;
   - ``.pdf`` with ``--parser pymupdf`` (default, offline, CPU): ``navisio_parsing parse`` then ``main.py``;
   - ``.pdf`` with ``--parser full``: ``main.py`` on the PDF (Docling and model-chosen rules; needs the
     team's environment and models, e.g. the GPU workstation).
2. Copy the document folder (``document.json``, ``segmentation/``) to ``data/upstream/<doc_id>/`` and the PDF
   to ``data/policies/<doc_id>.pdf``.
3. Add or replace the entry in the registry and validate the whole registry; on any error the registry is
   left unchanged.

The pipeline runs in its own interpreter (``--parsing-python`` or ``$NAVISIO_PARSING_PYTHON``, default
``<Parsing>/.venv/bin/python``), so the engine's environment does not need the pipeline's dependencies.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .adapter import DataError, load_registry


class IngestError(RuntimeError):
    pass


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:60] or "document"


def _python(parsing: Path, explicit: str | None) -> str:
    for candidate in (
        explicit,
        os.environ.get("NAVISIO_PARSING_PYTHON"),
        str(parsing / ".venv" / "bin" / "python"),
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return sys.executable


def _run(cmd: list[str], cwd: Path, env: dict | None = None) -> None:
    done = subprocess.run(
        cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        tail = "\n".join((done.stdout + done.stderr).strip().splitlines()[-15:])
        raise IngestError(f"pipeline step failed: {' '.join(cmd[:4])} ...\n{tail}")


def run_pipeline(
    source: Path,
    parsing: Path,
    work: Path,
    *,
    parser: str = "pymupdf",
    carrier: str | None = None,
    python: str | None = None,
    extra: list[str] | None = None,
) -> Path:
    """Run the Parsing pipeline; return the main.py document folder."""
    parsing = parsing.resolve()
    if not (parsing / "main.py").exists():
        raise IngestError(f"{parsing}: not a Parsing checkout (main.py missing)")
    py = _python(parsing, python)
    inputs = work / "in"
    inputs.mkdir(parents=True)
    stem = slug(source.stem)
    if source.suffix.lower() == ".json":
        shutil.copy(source, inputs / f"{stem}.json")
    elif source.suffix.lower() == ".pdf" and parser == "pymupdf":
        env = {**os.environ, "PYTHONPATH": str(parsing / "parsing")}
        cmd = [
            py,
            "-m",
            "navisio_parsing",
            "parse",
            str(source.resolve()),
            "--parser",
            "pymupdf",
            "-o",
            str(inputs / f"{stem}.json"),
        ]
        if carrier:
            cmd += ["--carrier", carrier]
        _run(cmd, parsing, env)
    elif source.suffix.lower() == ".pdf" and parser == "full":
        shutil.copy(source, inputs / f"{stem}.pdf")
    else:
        raise IngestError(f"{source}: expected a .pdf or a parser .json")
    cmd = [py, "main.py", str(inputs), "-o", str(work / "out"), "--no-kb"]
    if parser != "full":
        cmd += ["--embed-model", "tfidf", "--no-label-model"]
    if parser == "full" and carrier:
        cmd += ["--carrier", carrier]
    _run(cmd + list(extra or []), parsing)
    folder = work / "out" / stem
    if not (folder / "segmentation" / "segments.json").exists():
        raise IngestError(f"pipeline produced no segmentation for {source.name}")
    return folder


def register(
    folder: Path,
    registry: Path,
    *,
    doc_id: str,
    insurer: str,
    product: str,
    edition: str,
    pdf: Path | None = None,
    aliases: list[str] | None = None,
) -> dict:
    """Copy a main.py document folder into data/upstream and add it to the registry (atomic)."""
    registry = registry.resolve()
    root = registry.parent.parent
    meta = json.loads((folder / "document.json").read_text(encoding="utf-8"))
    dest = root / "data" / "upstream" / doc_id
    backup = registry.read_text(encoding="utf-8") if registry.exists() else None
    old_dest = None
    if dest.exists():
        old_dest = Path(tempfile.mkdtemp()) / "previous"
        shutil.move(str(dest), old_dest)
    try:
        (dest / "segmentation").mkdir(parents=True)
        shutil.copy(folder / "document.json", dest / "document.json")
        for name in ("segments.json", "chunks.json", "report.json"):
            if (folder / "segmentation" / name).exists():
                shutil.copy(
                    folder / "segmentation" / name, dest / "segmentation" / name
                )
        entry = {
            "doc_id": doc_id,
            "aliases": aliases or [],
            "insurer": insurer,
            "product": product,
            "edition": edition,
            "language": "it",
            "source": {"kind": "main_output", "path": str(dest.relative_to(root))},
            "upstream_doc_id": meta["doc_id"],
        }
        if pdf is not None:
            target = root / "data" / "policies" / f"{doc_id}.pdf"
            target.parent.mkdir(parents=True, exist_ok=True)
            if pdf.resolve() != target.resolve():
                shutil.copy(pdf, target)
            entry["pdf"] = str(target.relative_to(root))
        data = (
            json.loads(backup)
            if backup
            else {"registry_version": "1.0", "documents": []}
        )
        data["documents"] = [d for d in data["documents"] if d["doc_id"] != doc_id] + [
            entry
        ]
        registry.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        corpus = load_registry(registry)
    except (DataError, OSError, KeyError, ValueError) as exc:
        if backup is None:
            registry.unlink(missing_ok=True)
        else:
            registry.write_text(backup, encoding="utf-8")
        shutil.rmtree(dest, ignore_errors=True)
        if old_dest is not None:
            shutil.move(str(old_dest), dest)
        raise IngestError(f"registration failed, registry unchanged: {exc}") from exc
    if old_dest is not None:
        shutil.rmtree(old_dest.parent, ignore_errors=True)
    doc = corpus.documents[doc_id]
    state = meta.get("state")
    return {
        "doc_id": doc_id,
        "segments": len(doc.segments),
        "chunks": len(doc.chunks),
        "pipeline_state": state,
        "pipeline_reasons": meta.get("reasons", []),
        "warnings": [w for w in corpus.warnings if doc_id in w or meta["doc_id"] in w][
            :10
        ],
        "registry": str(registry),
    }


def ingest(
    source: Path,
    parsing: Path,
    registry: Path,
    *,
    insurer: str,
    product: str,
    edition: str,
    doc_id: str | None = None,
    parser: str = "pymupdf",
    carrier: str | None = None,
    python: str | None = None,
    aliases: list[str] | None = None,
    extra: list[str] | None = None,
) -> dict:
    source = Path(source)
    doc_id = doc_id or slug(f"{insurer.split()[0]}_{product}_{edition}")
    with tempfile.TemporaryDirectory() as tmp:
        folder = run_pipeline(
            source,
            Path(parsing),
            Path(tmp),
            parser=parser,
            carrier=carrier,
            python=python,
            extra=extra,
        )
        return register(
            folder,
            Path(registry),
            doc_id=doc_id,
            insurer=insurer,
            product=product,
            edition=edition,
            pdf=source if source.suffix.lower() == ".pdf" else None,
            aliases=aliases,
        )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Add a policy document to the comparison engine"
    )
    ap.add_argument(
        "source",
        type=Path,
        help="policy PDF, or a parser JSON from the Parsing pipeline",
    )
    ap.add_argument(
        "--parsing",
        type=Path,
        default=Path(os.environ.get("NAVISIO_PARSING_DIR", "../Parsing")),
        help="checkout of LIU-Codebase/Parsing (default $NAVISIO_PARSING_DIR or ../Parsing)",
    )
    ap.add_argument("--registry", type=Path, default=Path("data/kb_registry.json"))
    ap.add_argument("--insurer", required=True)
    ap.add_argument("--product", required=True)
    ap.add_argument("--edition", required=True)
    ap.add_argument(
        "--doc-id",
        default=None,
        help="canonical id (default: from insurer, product, edition)",
    )
    ap.add_argument(
        "--alias",
        action="append",
        default=[],
        help="another accepted name (repeatable)",
    )
    ap.add_argument(
        "--parser",
        choices=["pymupdf", "full"],
        default="pymupdf",
        help="pymupdf: offline rules-only parsing; full: the team's Docling + model pipeline",
    )
    ap.add_argument(
        "--carrier", default=None, help="Parsing carrier file name, if one exists"
    )
    ap.add_argument(
        "--parsing-python",
        default=None,
        help="interpreter with the pipeline's dependencies",
    )
    args, extra = ap.parse_known_args(argv)
    try:
        result = ingest(
            args.source,
            args.parsing,
            args.registry,
            insurer=args.insurer,
            product=args.product,
            edition=args.edition,
            doc_id=args.doc_id,
            parser=args.parser,
            carrier=args.carrier,
            python=args.parsing_python,
            aliases=args.alias,
            extra=extra,
        )
    except IngestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

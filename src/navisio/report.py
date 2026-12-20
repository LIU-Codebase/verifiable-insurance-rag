"""Comparison report: short text summary plus side-by-side tables, as data, Markdown and HTML.

    .venv/bin/navisio-report --registry data/kb_registry.json \\
        --documents zurich_impresa_2023 allianz_impresa_sicura_2026 \\
        --question "Is snow-load collapse covered?" --out report.html

Built only from a ``Service.analyze`` result: every cell cites the article and page it comes from, and
review-only material is labelled as such. Nothing here decides a customer's cover.
"""

import argparse
import html
import json
import re
import sys
from pathlib import Path

STATUS_LABEL = {
    "optional_requires_schedule": "Optional add-on (only if selected in the schedule)",
    "excluded_unless_optional_selected": "Excluded, unless an optional add-on is selected",
    "excluded_in_general_terms": "Excluded in the general terms",
    "conditional_on_schedule": "Depends on a condition in the schedule",
    "provision_found": "Governing article found (no activation condition detected)",
    "no_matching_provision": "No matching article found",
}
OUTCOME_LABEL = {
    "same": "Same",
    "different": "Different",
    "conditional_difference": "Differs under conditions",
    "not_comparable": "Not comparable on equal terms",
    "insufficient_evidence": "Not established for every product",
    "candidate_alignment": "Candidate (model proposal)",
}


def _clean(text: str, limit: int | None = None) -> str:
    t = re.sub(r"\s+", " ", text or "").strip()
    if limit and len(t) > limit:
        t = t[:limit].rsplit(" ", 1)[0] + " …"
    return t


def _title(p: dict) -> str:
    """Article heading without its leading number ("Art. 2.15 - ", "2.7.8 ", "A3.1) ")."""
    return (
        re.sub(
            r"^(?:Art\.\s*)?[A-Z]?\d+(?:\.\d+)*\.?\)?\s*[-–]?\s*", "", p["heading"]
        ).strip()
        or p["heading"]
    )


def _pages(q: dict | None) -> str:
    return ("p. " + ", ".join(map(str, q["pages"]))) if q and q.get("pages") else ""


def build(result: dict) -> dict:
    """Structured report: summary lines and tables (lists of rows) for any front end."""
    docs = result["documents"]
    names = [f"{d['insurer']} · {d['product']} ({d['edition']})" for d in docs]
    review = result.get("review_supplement") or {}
    governing = {
        d["doc_id"]: d
        for d in ((review.get("governing_provisions") or {}).get("documents") or [])
    }

    summary = []
    provisions_table = {"columns": ["", *names], "rows": []}
    rows = {
        k: []
        for k in (
            "Status in the general terms",
            "Governing article",
            "Activation",
            "Exclusions named",
            "Key figures",
            "Conditions and limits",
            "Opening wording",
        )
    }
    for d in docs:
        g = governing.get(d["doc_id"])
        if not g:
            for cells in rows.values():
                cells.append("—")
            continue
        top = next((p for p in g["provisions"] if p.get("match") != "text"), None)
        rows["Status in the general terms"].append(STATUS_LABEL[g["status"]])
        rows["Governing article"].append(
            "; ".join(
                f"Art. {p['article']} {_clean(_title(p), 60)}"
                + (" (found in text)" if p.get("match") == "text" else "")
                for p in g["provisions"][:4]
            )
            or "—"
        )
        rows["Activation"].append(
            (
                {
                    "optional": "Optional",
                    "conditional": "Conditional",
                    "exclusion": "Exclusion article",
                    "none_detected": "None detected",
                }[top["activation"]]
                + (
                    f": {_clean(top['activation_basis'], 110)}"
                    if top and top.get("activation_basis")
                    else ""
                )
            )
            if top
            else "—"
        )
        rows["Exclusions named"].append(
            "; ".join(
                f"Art. {e['article']}: {_clean(e['source']['quote'], 70)}"
                + (
                    f" (bought back by art. {', '.join(e['bought_back_by'])})"
                    if e["bought_back_by"]
                    else ""
                )
                for e in g["exclusions"][:3]
            )
            or "—"
        )
        figs = [f for p in g["provisions"][:2] for f in p["figures"]][:4]
        rows["Key figures"].append(
            "; ".join(
                f"{f['figure']} ({_clean(f['source']['quote'], 80)})" for f in figs
            )
            or "—"
        )
        conds = [c for p in g["provisions"][:2] for c in p.get("conditions", [])][:3]
        rows["Conditions and limits"].append(
            "; ".join(
                f"{_clean(c['source']['quote'], 160)} [{_pages(c['source'])}]"
                for c in conds
            )
            or "—"
        )
        rows["Opening wording"].append(
            f"{_clean(top['opening']['quote'], 220)} [{_pages(top['opening'])}]"
            if top and top.get("opening")
            else "—"
        )
        summary.append(f"{names[docs.index(d)]}: {g['summary']}")
    provisions_table["rows"] = [[k, *v] for k, v in rows.items()]

    comparison_table = {"columns": ["Topic", *names, "Result", "Check"], "rows": []}
    for c in result.get("comparisons", []):
        if c["outcome"] == "insufficient_evidence" and not any(
            s.get("values") for s in c["products"]
        ):
            continue
        by_doc = {s["doc_id"]: s for s in c["products"]}
        cells = [
            ", ".join(by_doc.get(d["doc_id"], {}).get("values") or [])
            or "not established"
            for d in docs
        ]
        comparison_table["rows"].append(
            [
                f"{c['section']} · {c['concept']}".replace("_", " "),
                *cells,
                OUTCOME_LABEL.get(c["outcome"], c["outcome"]),
                c["verification_status"].replace("_", " "),
            ]
        )
        summary.append(
            f"{c['section']} · {c['concept'].replace('_', ' ')}: {OUTCOME_LABEL.get(c['outcome'], c['outcome'])}. {_clean(c['explanation'], 200)}"
        )

    calculations = [
        line.strip()
        for line in (review.get("calculations_markdown") or "").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    candidates = [
        {
            "document": f["doc_id"],
            "concept": f["concept"],
            "wording": _clean(f["wording"], 260),
        }
        for f in review.get("candidate_facts", [])
    ]
    ledger = {e["evidence_id"]: e for e in result.get("evidence", [])}
    sources = []
    for f in result.get("facts", [])[:40]:
        e = ledger.get(f["governing_evidence_id"])
        sources.append(
            {
                "document": f["doc_id"],
                "article": f.get("article"),
                "pages": f.get("pages"),
                "concept": f["concept"],
                "value": f.get("normalized_value"),
                "wording": _clean(f["wording"], 300),
                "evidence_id": f["governing_evidence_id"],
                "heading": e["heading_path"] if e else None,
            }
        )
    answer = review.get("model_answer") or None
    model_rows = []
    if answer and not answer.get("error"):
        names_by_id = {d["doc_id"]: n for d, n in zip(docs, names)}
        disagree = {c["doc_id"] for c in answer.get("conflicts", [])}
        for d in answer["documents"]:
            model_rows.append(
                {
                    "document": names_by_id.get(d["doc_id"], d["doc_id"]),
                    "status": d["status"].replace("_", " "),
                    "answer": d["answer"],
                    "supported": d["supported"],
                    "disagrees": d["doc_id"] in disagree,
                    "points": [
                        {
                            "statement": p["statement"],
                            "quote": _clean(p["source"]["quote"], 300),
                            "pages": p["source"]["pages"],
                            "chunk_id": p["source"]["chunk_id"],
                        }
                        for p in d["points"]
                    ],
                }
            )
        summary = [
            f"{r['document']}: {r['answer']}"
            + (
                " [model and document structure disagree: check the article]"
                if r["disagrees"]
                else ""
            )
            for r in model_rows
        ] + summary
    if not summary:
        summary.append(
            "No governing article or structured comparison was established for this question."
        )
    return {
        "title": "Policy comparison",
        "question": result["question"],
        "documents": names,
        "summary": summary,
        "model_answer": {
            "model": answer.get("model"),
            "documents": model_rows,
            "comparison": answer.get("comparison"),
            "conflicts": answer.get("conflicts", []),
            "rejected_points": answer.get("rejected_points", 0),
        }
        if model_rows
        else None,
        "provisions_table": provisions_table if governing else None,
        "comparison_table": comparison_table if comparison_table["rows"] else None,
        "calculations": calculations,
        "candidates": candidates,
        "sources": sources,
        "limitations": list(result.get("limitations", []))
        + [
            (
                "Review supplement rows (status, governing article, calculations, candidates) are machine-generated "
                "review material read from the document structure; a general set does not contain the customer's schedule."
            )
        ],
        "human_reviewed": False,
    }


def _md_table(t: dict) -> list[str]:
    esc = lambda s: str(s).replace("|", "\\|")
    out = [
        "| " + " | ".join(map(esc, t["columns"])) + " |",
        "|" + "---|" * len(t["columns"]),
    ]
    out += ["| " + " | ".join(map(esc, r)) + " |" for r in t["rows"]]
    return out


def to_markdown(r: dict) -> str:
    lines = [
        f"# {r['title']}",
        "",
        f"**Question:** {r['question']}",
        "",
        "**Documents:** " + "; ".join(r["documents"]),
        "",
        "## Summary",
        "",
    ] + [f"- {s}" for s in r["summary"]]
    if r.get("model_answer"):
        m = r["model_answer"]
        lines += [
            "",
            f"## Answer (model-written by {m['model']}; every quote checked against the source)",
            "",
        ]
        for d in m["documents"]:
            flag = ("" if d["supported"] else " (no verified support)") + (
                " (model and document structure disagree: check)"
                if d.get("disagrees")
                else ""
            )
            lines.append(f"**{d['document']} — {d['status']}**{flag}: {d['answer']}")
            lines += [
                f"- {p['statement']} — “{p['quote']}” (p. {', '.join(map(str, p['pages']))})"
                for p in d["points"]
            ]
            lines.append("")
        lines += [
            f"- Conflict: {c['doc_id']} model says {c['model_status']}, structure says {c['structural_status']}"
            for c in m["conflicts"]
        ]
        if m.get("comparison"):
            lines.append(f"**Comparison:** {m['comparison']}")
    if r["provisions_table"]:
        lines += ["", "## Governing provisions (review)", ""] + _md_table(
            r["provisions_table"]
        )
    if r["comparison_table"]:
        lines += ["", "## Structured comparisons", ""] + _md_table(
            r["comparison_table"]
        )
    if r["calculations"]:
        lines += ["", "## Conditional calculations (review)", ""] + [
            f"- {c}" for c in r["calculations"]
        ]
    if r["candidates"]:
        lines += ["", "## Candidate wording (review)", ""] + [
            f"- **{c['document']} · {c['concept']}**: {c['wording']}"
            for c in r["candidates"]
        ]
    if r["sources"]:
        lines += ["", "## Established facts and sources", ""] + [
            f"- {s['document']} · art. {s['article'] or '—'} · {', '.join(map(str, s['pages'] or []))} · "
            f"{s['concept']}{' = ' + s['value'] if s['value'] else ''}: {s['wording']} (`{s['evidence_id']}`)"
            for s in r["sources"]
        ]
    lines += ["", "## Limitations", ""] + [f"- {x}" for x in r["limitations"]]
    return "\n".join(lines) + "\n"


CSS = """body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#1f2328;line-height:1.5}
h1{font-size:1.6rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #d0d7de;padding-bottom:.3rem}
table{border-collapse:collapse;width:100%;font-size:.9rem;margin:.5rem 0}th,td{border:1px solid #d0d7de;padding:.45rem .6rem;vertical-align:top;text-align:left}
th{background:#f6f8fa}td:first-child{font-weight:600;background:#fbfbfc}.review{color:#57606a;font-size:.85rem}
.tag{display:inline-block;background:#fff8c5;border:1px solid #d4a72c;border-radius:4px;padding:0 .35rem;font-size:.75rem;margin-left:.4rem}
code{font-size:.75rem;color:#57606a;word-break:break-all}li{margin:.25rem 0}"""


def _html_table(t: dict) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in t["columns"])
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>"
        for row in t["rows"]
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def to_html(r: dict) -> str:
    e = html.escape
    parts = [
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{e(r['title'])}</title><style>{CSS}</style></head><body>",
        f"<h1>{e(r['title'])}</h1><p><strong>Question:</strong> {e(r['question'])}</p>",
        "<p><strong>Documents:</strong> "
        + "; ".join(e(d) for d in r["documents"])
        + "</p>",
        "<h2>Summary</h2><ul>"
        + "".join(f"<li>{e(s)}</li>" for s in r["summary"])
        + "</ul>",
    ]
    if r.get("model_answer"):
        m = r["model_answer"]
        block = [
            f"<h2>Answer<span class='tag'>model-written, quotes checked</span></h2><p class='review'>Model: {e(str(m['model']))}; points whose quote did not match the source were removed ({m['rejected_points']}).</p>"
        ]
        for d in m["documents"]:
            block.append(
                f"<h3>{e(d['document'])} — {e(d['status'])}{'' if d['supported'] else ' (no verified support)'}{' (model and document structure disagree: check)' if d.get('disagrees') else ''}</h3><p>{e(d['answer'])}</p><ul>"
                + "".join(
                    f"<li>{e(p['statement'])} — <em>“{e(p['quote'])}”</em> (p. {e(', '.join(map(str, p['pages'])))})</li>"
                    for p in d["points"]
                )
                + "</ul>"
            )
        block += [
            f"<p class='review'>Conflict: {e(c['doc_id'])} model says {e(c['model_status'])}, document structure says {e(c['structural_status'])}.</p>"
            for c in m["conflicts"]
        ]
        if m.get("comparison"):
            block.append(f"<p><strong>Comparison:</strong> {e(m['comparison'])}</p>")
        parts.append("".join(block))
    if r["provisions_table"]:
        parts.append(
            "<h2>Governing provisions<span class='tag'>review</span></h2>"
            + _html_table(r["provisions_table"])
        )
    if r["comparison_table"]:
        parts.append(
            "<h2>Structured comparisons</h2>" + _html_table(r["comparison_table"])
        )
    if r["calculations"]:
        parts.append(
            "<h2>Conditional calculations<span class='tag'>review</span></h2><ul>"
            + "".join(f"<li>{e(c)}</li>" for c in r["calculations"])
            + "</ul>"
        )
    if r["candidates"]:
        parts.append(
            "<h2>Candidate wording<span class='tag'>review</span></h2><ul>"
            + "".join(
                f"<li><strong>{e(c['document'])} · {e(c['concept'])}</strong>: {e(c['wording'])}</li>"
                for c in r["candidates"]
            )
            + "</ul>"
        )
    if r["sources"]:
        parts.append(
            "<h2>Established facts and sources</h2><ul>"
            + "".join(
                f"<li>{e(s['document'])} · art. {e(str(s['article'] or '—'))} · p. {e(', '.join(map(str, s['pages'] or [])))} · "
                f"{e(s['concept'])}{(' = ' + e(s['value'])) if s['value'] else ''}: {e(s['wording'])} <code>{e(s['evidence_id'])}</code></li>"
                for s in r["sources"]
            )
            + "</ul>"
        )
    parts.append(
        "<h2>Limitations</h2><ul class='review'>"
        + "".join(f"<li>{e(x)}</li>" for x in r["limitations"])
        + "</ul></body></html>"
    )
    return "".join(parts)


def main(argv=None) -> int:
    from .service import Service, ServiceError

    ap = argparse.ArgumentParser(
        description="Write a comparison report (HTML, Markdown or JSON)"
    )
    ap.add_argument("--registry", default="data/document_registry.json")
    ap.add_argument(
        "--documents",
        nargs="+",
        required=True,
        help="two or more document ids or aliases",
    )
    ap.add_argument("--question", required=True)
    ap.add_argument(
        "--out", type=Path, required=True, help="report.html, report.md or report.json"
    )
    args = ap.parse_args(argv)
    try:
        result = Service(args.registry).analyze(args.question, args.documents)
    except ServiceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    report = build(result)
    suffix = args.out.suffix.lower()
    text = (
        to_html(report)
        if suffix in (".html", ".htm")
        else to_markdown(report)
        if suffix == ".md"
        else json.dumps(report, ensure_ascii=False, indent=2)
    )
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({len(report['summary'])} summary lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

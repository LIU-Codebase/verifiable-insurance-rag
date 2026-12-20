"""Model-written answers whose every point is checked against the source text.

The model (Qwen via a local Ollama server) receives, per document, the articles chosen by the ranker with
their chunk ids and the structural findings (optional / excluded / condition notes). It must return JSON:
per document a short answer, a status and points, each point with the chunk id and a verbatim Italian quote.

Checks after generation (the model is never trusted on its own):
* every quote must occur in the cited chunk (whitespace-insensitive); otherwise the point is rejected;
* the model's status is compared with the structural status; disagreements are reported as conflicts;
* a document whose answer keeps no verified point is marked ``unsupported``.
"""

import json
import re
import time

from ..ollama_local import Ollama, options

LLM_MODEL = "qwen2.5:14b-instruct-q4_K_M"
STATUSES = [
    "covered_in_base_terms",
    "optional_add_on",
    "excluded",
    "conditional",
    "not_found",
]
STRUCTURAL_TO_MODEL = {
    "optional_requires_schedule": {"optional_add_on", "conditional"},
    "excluded_unless_optional_selected": {"excluded", "optional_add_on"},
    "excluded_in_general_terms": {"excluded"},
    "conditional_on_schedule": {"conditional", "optional_add_on"},
    "provision_found": {
        "covered_in_base_terms",
        "conditional",
        "excluded",
        "optional_add_on",
    },
    "no_matching_provision": set(STATUSES),
}

SCHEMA = {
    "type": "object",
    "properties": {
        "documents": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "answer": {"type": "string"},
                    "status": {"type": "string", "enum": STATUSES},
                    "points": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "statement": {"type": "string"},
                                "chunk_id": {"type": "string"},
                                "quote": {"type": "string"},
                            },
                            "required": ["statement", "chunk_id", "quote"],
                        },
                    },
                },
                "required": ["doc_id", "answer", "status", "points"],
            },
        },
        "comparison": {"type": "string"},
    },
    "required": ["documents", "comparison"],
}

SYSTEM = """You are an insurance-policy analyst. Answer ONLY from the policy passages provided.
Rules:
- For each document give a short answer in English, a status and 1-5 points.
- Every point must contain a verbatim quote copied exactly from ONE passage (Italian, at most 40 words) and that
  passage's chunk_id. Never translate or paraphrase inside "quote".
- status: covered_in_base_terms | optional_add_on (applies only if selected in the schedule) | excluded |
  conditional (depends on a stated condition) | not_found (the passages do not answer the question).
- A general policy set does not contain the customer's schedule: never say an optional guarantee applies.
- Respect the structural findings given for each article unless a passage clearly contradicts them.
- "Facts checked by rules" were extracted and verified against the contract: never contradict them. If a passage
  seems to disagree, say so in the answer instead of choosing one.
- Answer from the part of the policy the question is about (e.g. theft claims -> theft section, liability towards
  third parties -> liability section). Do not use a deadline, limit or rule from another section (such as legal
  protection or assistance) for a different kind of claim; if only such passages are given, use not_found.
- State limits, deadlines, percentages and conditions exactly as written. If unsure, say so and use not_found."""


def _norm(s: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        (s or "").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"'),
    ).strip()


def locate(chunk_text: str, quote: str) -> tuple[int, int] | None:
    """Exact span of ``quote`` in ``chunk_text`` ignoring whitespace/quote-mark differences."""
    q = _norm(quote).strip(' ."“”')
    if len(q) < 12:
        return None
    parts = [re.escape(p) for p in q.split(" ")]
    # re.escape leaves quote marks unescaped (Python >= 3.7): map them to every typographic form.
    pattern = (
        r"\s+".join(parts).replace("'", "['\u2019]").replace('"', '["\u201c\u201d]')
    )
    m = re.search(pattern, chunk_text)
    return (m.start(), m.end()) if m else None


NOTE = {
    "optional": "OPTIONAL (only if selected in the schedule)",
    "conditional": "CONDITIONAL",
    "exclusion": "EXCLUSION ARTICLE",
    "none_detected": "no activation condition detected",
}


SELECTION = {
    "rules": "articles chosen by the rule-based finder (heading names the topic)",
    "neural": "articles chosen by semantic search (check that they fit the question)",
}


def build_messages(
    corpus,
    found: dict,
    question: str,
    char_budget: int = 26000,
    facts: dict | None = None,
    calculations: str = "",
) -> tuple[list, dict]:
    """Prompt with per-document passages (chunk ids), structural findings and, if given, rule-checked facts.

    Returns (messages, chunks shown)."""
    chunks = {}
    facts = facts or {}
    fact_chars = sum(len(x) for rows in facts.values() for x in rows) + len(
        calculations or ""
    )
    per_doc = max(4000, (char_budget - fact_chars) // max(1, len(found["documents"])))
    blocks = []
    for d in found["documents"]:
        doc = corpus.documents[d["doc_id"]]
        lines = [
            f"## DOCUMENT {d['doc_id']} ({doc.insurer} - {doc.product}, {doc.edition})",
            f"Structural finding: {d['summary']}",
        ]
        if d.get("selection") in SELECTION:
            lines.append(f"Passages: {SELECTION[d['selection']]}")
        if facts.get(d["doc_id"]):
            lines.append("Facts checked by rules:\n" + "\n".join(facts[d["doc_id"]]))
        used, seen = 0, set()
        ordered = []
        for p in d["provisions"]:
            ordered.append(
                (
                    "head",
                    f"### Article {p['article']} - {p['heading']} [{NOTE[p['activation']]}]",
                )
            )
            ordered += [("chunk", cid) for cid in p.get("chunk_ids") or []]
        if d.get("exclusions"):
            ordered.append(("head", "### Exclusion wording that names the topic"))
            ordered += [("chunk", e["source"]["chunk_id"]) for e in d["exclusions"]]
        for kind, value in ordered:
            if kind == "head":
                lines.append(value)
                continue
            if value in seen or value not in doc.chunks or used >= per_doc:
                continue
            seen.add(value)
            text = doc.chunks[value].text[: per_doc - used]
            chunks[value] = (d["doc_id"], doc.chunks[value].text)
            lines.append(f"[chunk_id: {value}]\n{text}")
            used += len(text)
        blocks.append("\n".join(lines))
    calc = (
        f"\n\nCALCULATIONS checked by rules:\n{calculations.strip()}"
        if calculations.strip()
        else ""
    )
    user = (
        f"QUESTION: {question}\n\n"
        + "\n\n".join(blocks)
        + calc
        + "\n\nReturn the JSON for every document listed."
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ], chunks


def verify(raw: dict, found: dict, chunks: dict, corpus) -> dict:
    structural = {d["doc_id"]: d["status"] for d in found["documents"]}
    out_docs, conflicts, rejected = [], [], 0
    by_id = {
        d.get("doc_id"): d for d in raw.get("documents", []) if isinstance(d, dict)
    }
    for doc_id, s_status in structural.items():
        d = by_id.get(doc_id, {"answer": "", "status": "not_found", "points": []})
        points = []
        for p in d.get("points", []) or []:
            cid, quote = p.get("chunk_id", ""), p.get("quote", "")
            cited = cid
            ok = cid in chunks and chunks[cid][0] == doc_id
            span = locate(chunks[cid][1], quote) if ok else None
            if (
                span is None
            ):  # mis-copied chunk id: accept only an exact match in another chunk shown for this doc
                for other, (owner, text) in chunks.items():
                    if (
                        owner == doc_id
                        and other != cid
                        and (span := locate(text, quote))
                    ):
                        cid = other
                        break
            if span is None:
                rejected += 1
                points.append({**p, "verified": False})
                continue
            chunk = corpus.documents[doc_id].chunks[cid]
            points.append(
                {
                    "statement": p.get("statement", ""),
                    "verified": True,
                    "source": {
                        "doc_id": doc_id,
                        "chunk_id": cid,
                        "start": span[0],
                        "end": span[1],
                        "quote": chunk.text[span[0] : span[1]],
                        "pages": list(chunk.pages),
                        "heading_path": chunk.heading_path,
                    },
                    **({"cited_chunk_id": cited} if cited != cid else {}),
                }
            )
        status = d.get("status") if d.get("status") in STATUSES else "not_found"
        if status not in STRUCTURAL_TO_MODEL.get(s_status, set(STATUSES)):
            conflicts.append(
                {
                    "doc_id": doc_id,
                    "model_status": status,
                    "structural_status": s_status,
                }
            )
        # a not_found answer has nothing to support: drop its points (a quote "verifies" whatever it cites)
        verified = [] if status == "not_found" else [p for p in points if p["verified"]]
        out_docs.append(
            {
                "doc_id": doc_id,
                "answer": d.get("answer", ""),
                "status": status,
                "structural_status": s_status,
                "supported": bool(verified) or status == "not_found",
                "points": verified,
                "rejected_points": [p for p in points if not p["verified"]],
            }
        )
    return {
        "documents": out_docs,
        "comparison": raw.get("comparison", ""),
        "conflicts": conflicts,
        "rejected_points": rejected,
    }


class AnswerWriter:
    """Calls the local model with retries; a failed question returns an error record instead of raising."""

    def __init__(
        self,
        model: str = LLM_MODEL,
        base: str = "http://127.0.0.1:11434",
        context: int = 10240,
        max_tokens: int = 1800,
        client=None,
        retries: int = 2,
        retry_wait: float = 20.0,
    ):
        self.model = model
        self.client = client or Ollama(base, timeout=900)
        self.opts = options(max_tokens, context=context)
        # Prompt budget: ~2.8 characters per token for Italian legal text, leaving room for the system
        # prompt and the answer, so long questions never overflow the context window.
        self.char_budget = max(8000, int(2.8 * (context - max_tokens - 700)))
        self.retries, self.retry_wait = retries, retry_wait

    def answer(
        self,
        corpus,
        found: dict,
        question: str,
        facts: dict | None = None,
        calculations: str = "",
    ) -> dict:
        messages, chunks = build_messages(
            corpus, found, question, self.char_budget, facts, calculations
        )
        attempts, last_error = 0, None
        t = time.perf_counter()
        while attempts <= self.retries:
            attempts += 1
            try:
                reply = self.client.chat(self.model, messages, SCHEMA, self.opts)
                raw = json.loads(reply["message"]["content"])
                break
            except (
                ValueError,
                KeyError,
                OSError,
            ) as exc:  # HTTP 500 runner crash, timeout, bad JSON
                last_error = f"{type(exc).__name__}: {exc}"
                if attempts <= self.retries:
                    time.sleep(
                        self.retry_wait
                    )  # Ollama restarts its runner on the next request
        else:
            return {
                "model": self.model,
                "error": last_error,
                "attempts": attempts,
                "seconds": round(time.perf_counter() - t, 2),
                "documents": [],
                "conflicts": [],
                "rejected_points": 0,
            }
        checked = verify(raw, found, chunks, corpus)
        return {
            "model": self.model,
            "seconds": round(time.perf_counter() - t, 2),
            "attempts": attempts,
            "eval_tokens": reply.get("eval_count"),
            "prompt_tokens": reply.get("prompt_eval_count"),
            **checked,
        }


def markdown(ans: dict, products: dict) -> str:
    if not ans or ans.get("error"):
        return f"## Model answer\n\nNot available: {ans.get('error') if ans else 'not run'}\n"
    lines = [
        "## Model answer (quotes checked against the source)",
        "",
        (
            f"Model: `{ans['model']}`. Points whose quote did not match the cited passage were removed "
            f"({ans['rejected_points']} removed)."
        ),
        "",
    ]
    for d in ans["documents"]:
        lines.append(
            f"### {products.get(d['doc_id'], d['doc_id'])}: {d['status'].replace('_', ' ')}"
            + ("" if d["supported"] else " (no verified support)")
        )
        lines.append("")
        lines.append(d["answer"])
        for p in d["points"]:
            s = p["source"]
            lines.append(
                f"- {p['statement']} — “{_norm(s['quote'])}” (p. {', '.join(map(str, s['pages']))}, `{s['chunk_id']}`)"
            )
        lines.append("")
    for c in ans["conflicts"]:
        lines.append(
            f"- Conflict for {c['doc_id']}: model says {c['model_status']}, document structure says {c['structural_status']}."
        )
    if ans.get("comparison"):
        lines += ["", "**Comparison:** " + ans["comparison"]]
    return "\n".join(lines) + "\n"

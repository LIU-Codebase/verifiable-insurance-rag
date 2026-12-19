"""Opt-in postprocessing of the frozen ledger. Never mutate its facts or ranking."""

import re
from dataclasses import asdict, replace

from navisio.comparison import section_key
from navisio.engine import evidence_for, verify
from navisio.facts import propose, validate_fact

INLINE = re.compile(
    r"(?m)^(?P<gate>\([^\n()]+\)\s*)?Art\.\s*(?P<number>\d+(?:\.\d+)*)\.?\s*[-–]\s*",
    re.IGNORECASE,
)
WORLD = re.compile(r"tutt[oi] (?:i paesi del |il )mondo|qualsiasi paese", re.IGNORECASE)
EXCLUDED = re.compile(
    r"[, (]+(?:esclus[ie]|con esclusione dei sinistri verificatisi sul territorio (?:degli|di))\s+"
    r"((?:(?-i:(?:[A-Z]\.){2,})|[^.;)\n])+)",
    re.IGNORECASE,
)
ACTIVITY = re.compile(
    r"Limitatamente (?:alle seguenti attività|ad? .{1,80}la garanzia viene estesa alle seguenti attività)",
    re.IGNORECASE,
)
MODES = re.compile(r"esportazione (indiretta|diretta|occulta)\b", re.IGNORECASE)
DATA = re.compile(
    r"\b(?:cyber|digital files|software|data recovery|lost data|dati informatici)\b",
    re.IGNORECASE,
)
OUTSIDE = re.compile(r"\b(?:outdoors?|all.aperto|allo scoperto)\b", re.IGNORECASE)


def territory(ev, requested):
    """Emit conservative candidates. Keep the parent ID for the source validator."""
    section = section_key(ev.section_heading)
    if re.fullmatch(r"sezione \d+", section) and re.search(
        r"^L[’']Assicurazione R\.C\.P\. vale", ev.quote, re.IGNORECASE
    ):
        section = "RCP"
    if section not in requested or section not in {"RCT", "RCP"}:
        return
    matches = list(INLINE.finditer(ev.quote))
    if matches:
        parts = [
            (
                m["number"],
                ev.quote[
                    m.start() : matches[i + 1].start() if i + 1 < len(matches) else None
                ].strip(),
                m["gate"] or "",
            )
            for i, m in enumerate(matches)
        ]
    else:
        parts = [(ev.article, ev.quote, ev.heading_path.split(">")[-1])]
    for article, text, gate in parts:
        if not article or not text.endswith((".", ";")):
            continue
        if not re.search(r"territoriale", text if matches else gate, re.IGNORECASE):
            continue
        if re.search(r"\bnon vale per|\bnon si applica", text, re.IGNORECASE):
            continue
        if len(WORLD.findall(text)) != 1 or not re.search(
            r"\bvale per (?:i danni|i prodotti)", text, re.IGNORECASE
        ):
            continue
        if len(MODES.findall(gate)) > 1:
            continue
        mode = MODES.search(gate)
        if (mode and section != "RCP") or (matches and not mode):
            continue
        if mode:
            label = {
                "diretta": "direct export",
                "indiretta": "indirect export",
                "occulta": "undisclosed export",
            }[mode[1].lower()]
            if re.search(
                r"non svolga (?:un.)?esportazione diretta", gate, re.IGNORECASE
            ):
                label = "no direct export"
            elif re.search(r"\bnon\b", gate, re.IGNORECASE):
                continue
        else:
            label = "territorial rule"
        # Separate the ordinary reach from the activity-specific extension.
        split = ACTIVITY.search(text)
        if split and section != "RCT":
            continue
        base = text[: split.start()].strip() if split else text
        world = WORLD.search(base)
        if not world:
            continue
        excluded = EXCLUDED.match(base, world.end())
        reach = None
        concept = f"{section} · {label}"
        if (
            excluded
            and excluded[1][0].isupper()
            and not re.search(
                r"\b(?:danni|risarcimenti|prodotti|sinistri|pagamenti)\b",
                excluded[1],
                re.IGNORECASE,
            )
        ):
            reach = base[world.start() : excluded.end()]
            if base[excluded.end() :].startswith(")"):
                reach += ")"
            axis = (
                "delivery"
                if re.search(r"consegnati nei territori", base, re.IGNORECASE)
                else "ordinary rule"
            )
            concept += f" · excluded territory ({axis}): {excluded[1].strip()}"
        yield propose(
            ev,
            "coverage_basis",
            concept,
            base,
            value=reach,
            subclause=article,
            applicability="schedule_required"
            if mode and "scheda di polizza" in gate.lower()
            else "contractual_condition",
            customer_applicability="unknown",
            review_status="needs_review",
        )
        if split and re.search(
            r"attività.*?[:]", text[split.start() :], re.IGNORECASE | re.DOTALL
        ):
            activity = re.split(
                r"(?<=\.)\s+Qualora sia presente nella Scheda di Polizza la garanzia aggiuntiva",
                text[split.start() :],
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0]
            yield propose(
                ev,
                "exception",
                "RCT only · listed activity exception; no inference for RCP",
                activity,
                subclause=article,
                customer_applicability="unknown",
                review_status="needs_review",
            )


def continuations(doc, selected, question):
    """At most two additional chunks per insurer, within already selected segments."""
    theft = OUTSIDE.search(question) and re.search(
        r"theft|furto", question, re.IGNORECASE
    )
    cyber = DATA.search(question)
    if not (theft or cyber):
        return
    seen = {e.chunk_id for e in selected}
    by_segment = {e.logical_segment_id: e for e in selected}
    topical = set()
    count = 0
    for chunk in doc.chunks.values():
        ev = by_segment.get(chunk.logical_segment_id)
        if not ev or chunk.chunk_id in seen or chunk.heading_path != ev.heading_path:
            continue
        if INLINE.search(chunk.text):
            continue
        scope = section_key(ev.section_heading)
        if (
            theft
            and scope == "theft"
            and re.search(r"esclusion", ev.heading_path, re.IGNORECASE)
        ):
            direct = OUTSIDE.search(chunk.text)
            linked = re.search(
                r"garanzie aggiuntive opzionali", chunk.text, re.IGNORECASE
            )
        elif (
            cyber
            and scope == "fire"
            and re.search(r"esclusion", ev.heading_path, re.IGNORECASE)
        ):
            direct = DATA.search(chunk.text)
            linked = re.search(
                r"^Sono tuttavia compresi.*precedenti punti", chunk.text, re.IGNORECASE
            )
        else:
            continue
        if direct:
            topical.add(chunk.logical_segment_id)
        if direct or (linked and chunk.logical_segment_id in topical):
            yield chunk, ev
            count += 1
            if count == 2:
                return


def supplement(corpus, result):
    evidence = list(result.evidence)
    additions = []
    for item in result.side_by_side:
        doc = corpus.documents[item.doc_id]
        selected = [e for e in evidence if e.doc_id == item.doc_id]
        for chunk, parent in continuations(doc, selected, result.query.question):
            ev = replace(
                evidence_for(chunk, result.query, full_chunk=True),
                edition=parent.edition,
                article=parent.article,
                section_heading=parent.section_heading,
                retrieval_reason="Relevant continuation of " + parent.evidence_id,
            )
            additions.append(replace(ev, provenance=verify(corpus, ev).provenance))
    ledger = {e.evidence_id: e for e in evidence + additions}
    facts = [f for e in evidence for f in territory(e, result.query.sections)]
    lines = []
    for f in facts:
        validate_fact(f, ledger)
        ev = ledger[f.governing_evidence_id]
        start = ev.start + ev.quote.index(f.wording)
        lines.append(
            f"**{ev.doc_id} · {f.concept}** (art. {f.subclause}, source metadata {ev.article})\n\n"
            f"{f.wording}\n\n`{ev.evidence_id}` · chunk offsets [{start}, {start + len(f.wording)})"
        )
    # Include the selected grant alongside the continuation only where it
    # explicitly names the exclusion and its letter. No purchase is inferred.
    context = []
    for ev in evidence:
        if section_key(ev.section_heading) != "theft" or not OUTSIDE.search(
            ev.heading_path
        ):
            continue
        ref = re.search(
            r"comma ([a-z])\) dell.articolo (\d+(?:\.\d+)*)", ev.quote, re.IGNORECASE
        )
        if ref and any(
            e.doc_id == ev.doc_id
            and e.section_heading == ev.section_heading
            and e.article == ref[2]
            and re.search(
                r"\b" + ref[1] + r"\) [^;]*all.aperto", e.quote, re.IGNORECASE
            )
            for e in additions
        ):
            context.append(ev)
    for e in additions:
        if section_key(e.section_heading) != "fire":
            continue
        for other in evidence:
            if (
                other.doc_id == e.doc_id
                and other.logical_segment_id == e.logical_segment_id
                and other.heading_path == e.heading_path
                and other not in context
                and (number := re.match(r"^(\d+)\. ", other.quote))
                and re.search(r"paragrafo " + number[1] + r"\b", e.quote, re.IGNORECASE)
            ):
                context.append(other)
    for e in additions + context:
        verify(corpus, e)
        lines.append(
            f"**Source excerpt (may be partial) · {e.doc_id} · {e.heading_path}**\n\n{e.quote}\n\n`{e.evidence_id}`"
        )
    if not lines:
        return None
    return {
        "facts": [asdict(f) for f in facts],
        "continuations": [asdict(e) for e in additions],
        "existing_context_ids": [e.evidence_id for e in context],
        "markdown": "## Supplemental wording for review\n\nCustomer election remains unknown. Read geographical phrases with their exclusions and conditions. Source excerpts are separate review material. No transfer of conditions or finding of customer cover.\n\n"
        + "\n\n".join(lines)
        + "\n",
    }

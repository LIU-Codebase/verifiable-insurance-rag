"""Evaluate requested facets against existing outputs. Never used during generation."""

import re

from .comparison import section_key
from .engine import verify
from .facts import validate_fact


def validate_links(corpus, result):
    ledger = {e.evidence_id: e for e in result.evidence}
    facts = {f.fact_id: f for f in result.contract_facts}
    if len(ledger) != len(result.evidence) or len(facts) != len(result.contract_facts):
        raise ValueError("Duplicate ledger identifier")
    if result.audit != [verify(corpus, ev) for ev in result.evidence]:
        raise ValueError("Audit does not match source verification")

    def resolve(index, ids, doc_id):
        for key in ids:
            if key not in index or index[key].doc_id != doc_id:
                raise ValueError(f"Invalid reference for {doc_id}: {key}")

    for ev in ledger.values():
        resolve(ledger, (link.evidence_id for link in ev.related_evidence), ev.doc_id)
    for fact in facts.values():
        validate_fact(fact, ledger)
    for item in result.side_by_side:
        resolve(ledger, (c.evidence_id for c in item.candidates), item.doc_id)
        resolve(facts, item.contract_fact_ids, item.doc_id)
        for clause in item.facts:
            resolve(ledger, clause.evidence_ids, item.doc_id)
    for rel in result.relationships:
        resolve(facts, [rel.source_fact_id], rel.doc_id)
        resolve(ledger, (*rel.activation_evidence_ids, *rel.evidence_ids), rel.doc_id)
    for conflict in result.potential_conflicts:
        resolve(facts, conflict.fact_ids, conflict.doc_id)
        resolve(ledger, conflict.evidence_ids, conflict.doc_id)
    for row in result.comparisons:
        for side in row.products:
            resolve(facts, (*side.fact_ids, *side.qualification_fact_ids), side.doc_id)
            resolve(
                ledger,
                (
                    *side.evidence_ids,
                    *side.exclusion_evidence,
                    *side.exception_evidence,
                    *side.activation_evidence,
                    *side.condition_evidence,
                ),
                side.doc_id,
            )


def in_scope(intent, heading, wording):
    section = intent["section"]
    if not section or section_key(heading) == section:
        return True
    # Some structural roots carry only a section number. Record lexical
    # candidates under that root only when wording names the subject.
    return (
        re.fullmatch(r"sezione [0-9]+", section_key(heading)) is not None
        and "subject_cue" in intent
        and re.search(intent["subject_cue"], wording, re.IGNORECASE) is not None
    )


def assess(result, intents):
    docs = {item.doc_id for item in result.side_by_side}
    details = []
    gaps = set()
    for intent in intents:
        section = intent["section"]
        matches = []
        for row in result.comparisons:
            if (
                row.concept == intent.get("comparison")
                and row.section == section
                and row.guarantee == intent["guarantee"]
                and row.outcome in {"same", "different", "conditional_difference"}
                and {side.doc_id for side in row.products} == docs
                and all(
                    side.fact_ids
                    and side.evidence_ids
                    and getattr(side, intent.get("qualification", "fact_ids"))
                    for side in row.products
                )
            ):
                matches.append(row.comparison_id)
        cue = intent.get("cue")

        evidence = [
            e
            for e in result.evidence
            if cue
            and in_scope(intent, e.section_heading, e.quote)
            and re.search(cue, e.heading_path + "\n" + e.quote, re.IGNORECASE)
        ]
        facts = [
            f.fact_id
            for f in result.contract_facts
            if cue
            and in_scope(intent, f.insurance_section, f.wording)
            and f.review_status == "established"
            and f.fact_type in intent.get("fact_types", ())
            and re.search(cue, f.wording, re.IGNORECASE)
        ]
        missing = sorted(docs - {e.doc_id for e in evidence}) if cue else []
        local = set()
        if not matches:
            local.update(intent.get("gaps", ()))
            if missing:
                local.add("retrieval failure")
            if evidence and not facts:
                local.add("fact extraction failure")
            if (facts or not cue) and intent.get("stage") != "calculation":
                local.add("clause alignment failure")
        gaps.update(local)
        details.append(
            {
                "facet": intent["label"],
                "comparison_ids": matches,
                "candidate_fact_ids": facts,
                "candidate_evidence_ids": [e.evidence_id for e in evidence],
                "documents_without_evidence_cue": missing,
                "missing_capabilities": sorted(local),
            }
        )
    if not details:
        coverage = "requires_review"
        gaps.add("intent review needed")
    elif all(d["comparison_ids"] for d in details):
        coverage = "supported"
    elif any(d["comparison_ids"] or d["candidate_fact_ids"] for d in details):
        coverage = "partially_supported"
    else:
        coverage = "unsupported"
    return {
        "coverage": coverage,
        "requires_review": coverage != "supported",
        "missing_capabilities": sorted(gaps),
        "facets": details,
    }

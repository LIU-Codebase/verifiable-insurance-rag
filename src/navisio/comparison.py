"""Compare product wording only where the subject and contractual scope align."""

import hashlib
import json
import re
from dataclasses import replace
from itertools import combinations

from . import premium
from .contract import REFERENCE, normalized
from .facts import title, validate_fact
from .models import (
    ComparisonSide,
    ContractFact,
    Document,
    Evidence,
    ProductComparison,
    ProvisionRelationship,
    Query,
)
from .retrieval import terminology
from .subclauses import (
    SUFFIX,
    anchors,
    group_rule,
    restricted_reference,
    scope_restriction,
)


def relationships(
    facts: list[ContractFact], ledger: dict[str, Evidence]
) -> list[ProvisionRelationship]:
    rows = []
    for f in facts:
        source = ledger[f.governing_evidence_id]
        if (
            f.fact_type == "coverage_dependency"
            and f.interruption
            and f.interruption.referenced_section
        ):
            rows.append(
                ProvisionRelationship(
                    f.doc_id,
                    f.edition,
                    f.insurance_section,
                    f.fact_id,
                    f.article,
                    f.subclause,
                    None,
                    None,
                    "depends_on_section",
                    "identified_in_governing_wording",
                    f.wording,
                    f.activation_conditions,
                    f.supporting_evidence_ids,
                    target_section=f.interruption.referenced_section,
                )
            )
        if f.fact_type == "optional_guarantee":
            group = any(group_rule(source.quote))
            rows.append(
                ProvisionRelationship(
                    f.doc_id,
                    f.edition,
                    f.insurance_section,
                    f.fact_id,
                    f.article,
                    None,
                    None if group else f.article,
                    None,
                    "requires_activation",
                    "following_guarantees_unmapped" if group else "governing_provision",
                    f.wording,
                    f.activation_conditions,
                    (source.evidence_id,),
                )
            )
        opening = f.wording.split("\n\n", 1)[0]
        if f.fact_type == "exception":
            relation = "derogates_from"
            start = opening.casefold().index("deroga")
        elif f.fact_type == "exclusion" and (restriction := scope_restriction(opening)):
            relation = "scoped_exclusion"
            start = restriction.start()
        else:
            continue
        ref = REFERENCE.search(opening, start)
        if not ref:
            continue
        suffix = SUFFIX.match(opening, ref.end())
        letter = suffix[1].lower() if suffix else None
        unclear = (not letter and restricted_reference(opening, ref.end())) or (
            suffix and re.match(r"\s*(?:e|,|o)\s+[a-z]\)", opening[suffix.end() :])
        )
        candidates = [
            e
            for e in ledger.values()
            if (e.doc_id, e.edition, e.section_heading, e.article)
            == (f.doc_id, f.edition, f.insurance_section, ref[1])
        ]
        linked = {
            l.evidence_id
            for l in source.related_evidence
            if l.relation.startswith("explicit reference")
        }
        hits = [
            (e, span)
            for e in candidates
            for span in (anchors(e.quote, letter) if letter else [None])
        ]
        # Multiple chunks of one logical article still identify a single article.
        if not letter and hits and len({e.logical_segment_id for e, _ in hits}) == 1:
            hits = [(e, span) for e, span in hits if e.evidence_id in linked][:1]
        resolved = (
            not unclear
            and len(hits) == 1
            and len({e.logical_segment_id for e in candidates}) == 1
            and hits[0][0].evidence_id in linked
        )
        ids = (source.evidence_id,)
        target_span = None
        if resolved:
            e, span = hits[0]
            ids += (e.evidence_id,)
            if span:
                target_span = (e.start + span[0], e.start + span[1])
        rows.append(
            ProvisionRelationship(
                f.doc_id,
                f.edition,
                f.insurance_section,
                f.fact_id,
                f.article,
                f.subclause,
                ref[1],
                letter,
                relation,
                ("letter_anchor" if letter else "article_reference")
                if resolved
                else "unresolved",
                opening,
                f.activation_conditions,
                ids,
                target_span,
            )
        )
    return rows


def section_key(heading):
    phrase = " " + normalized(heading) + " "
    matches = [
        key
        for key, names in terminology()["sections"].items()
        if any(" " + normalized(name) + " " in phrase for name in names)
    ]
    if "fire" in matches and "property damage" in matches:
        matches.remove("property damage")
    return matches[0] if len(matches) == 1 else normalized(heading)


def subject(text):
    name = normalized(text)
    for key, aliases in terminology()["sections"].items():
        if name in {normalized(a) for a in aliases}:
            return key
    return name


def activation_subject(f):
    if f.fact_type == "guarantee_activation":
        return subject(f.concept)
    # Match a named guarantee, never the unscoped optional-guarantees preamble.
    m = re.fullmatch(r"Garanzia (.+?)(?: \(.*\))?", f.concept, re.IGNORECASE)
    if (
        f.fact_type == "optional_guarantee"
        and m
        and normalized(m[1]) not in {"facoltativa", "opzionale"}
    ):
        return subject(m[1])
    return None


def risk_state(f):
    name = activation_subject(f)
    if name:
        return name, f.normalized_value
    if f.fact_type == "exclusion":
        m = re.fullmatch(
            r"Sono esclusi i danni da ([\w -]+)\.", f.wording, re.IGNORECASE
        )
        if m:
            return subject(m[1]), "explicitly_excluded"
    if f.fact_type == "insured_event" and re.fullmatch(
        r"[\w -]+", f.normalized_value or ""
    ):
        return subject(f.normalized_value), "listed_event"
    return None


def guarantee_context(ev):
    # A numbered specialty guarantee nested under a section is narrower than
    # the section itself. Only navigation questions can be discarded.
    return " / ".join(
        normalized(p)
        for p in ev.heading_path.split(">")[1:-1]
        if p.strip() and not p.strip().endswith("?")
    )


def keys_for(f):
    bi = {
        "business_interruption_trigger": "interruption_trigger",
        "coverage_dependency": "coverage_dependency",
        "indemnity_basis": "indemnity_basis",
        "waiting_period": "waiting_period",
        "indemnity_period": "indemnity_period",
        "coverage_duration": "coverage_duration",
    }
    if f.fact_type in bi and f.concept not in {"named extension", "expense component"}:
        return (bi[f.fact_type], "insured interruption"), f.normalized_value
    if f.fact_type == "notification_deadline":
        return (
            "notification_deadline",
            "authority report" if f.concept == "authority report" else "claims notice",
        ), f.normalized_value
    if f.fact_type == "coverage_basis":
        return ("coverage_basis", "section grant"), f.normalized_value
    if f.fact_type == "coverage_limit":
        return (
            "coverage_limit",
            subject(f.concept.split(" / ")[0]),
        ), f.normalized_value
    risk = risk_state(f)
    if risk:
        return ("risk_treatment", risk[0]), risk[1]
    return None


def unique(values):
    return tuple(dict.fromkeys(values))


def make_side(doc, rows, rels, ledger):
    facts = [f for f, _ in rows]
    exclusions = unique(e for f in facts for e in f.related_exclusions)
    exceptions = unique(
        [e for f in facts for e in f.related_exceptions]
        + [
            r.evidence_ids[0]
            for r in rels
            if r.relation == "derogates_from"
            and r.resolution != "unresolved"
            and ledger[r.evidence_ids[-1]].logical_segment_id
            in {ledger[e].logical_segment_id for e in exclusions}
            and r.doc_id == doc.doc_id
            and r.edition == doc.edition
        ]
    )
    return ComparisonSide(
        doc.doc_id,
        doc.product,
        doc.edition,
        unique(f.insurance_section for f in facts),
        tuple(f.fact_id for f in facts),
        unique(v for _, v in rows if v is not None),
        unique(e for f in facts for e in f.supporting_evidence_ids),
        exclusions,
        exceptions,
        unique(e for f in facts for e in f.activation_conditions),
        unique(p for f in facts for p in f.schedule_parameters),
        unique(f.numeric_context for f in facts if f.numeric_context),
    )


def decide(concept, rows, sides):
    if any(not r for r in rows):
        return (
            "insufficient_evidence",
            "A matching fact is missing for at least one product.",
        )
    if any(f.review_status != "established" for rr in rows for f, _ in rr):
        return "insufficient_evidence", "A governing fact still requires review."
    if concept == "coverage_limit":
        contexts = {f.numeric_context for rr in rows for f, _ in rr}
        if (
            len(contexts) != 1
            or any(len(c) != 5 for c in contexts)
            or any(
                f.applicability != "product_wording"
                or f.related_exclusions
                or f.activation_conditions
                for rr in rows
                for f, _ in rr
            )
        ):
            return (
                "not_comparable",
                "The nominal limits have different or incomplete currency, period, valuation, deductible or activation terms.",
            )
    if any(len(s.values) != 1 for s in sides):
        return (
            "not_comparable",
            "The evidence does not identify one treatment per product.",
        )
    a, b = (s.values[0] for s in sides)
    if concept == "coverage_limit":
        return (
            "same" if a == b else "different"
        ), f"The nominal limits are EUR {a} and EUR {b} on matching documented terms."
    if concept == "instalment_option":
        return (
            "not_comparable",
            "The payment options are recorded at the level of detail supplied by each passage.",
        )
    if concept == "premium_suspension":
        if any(
            section_key(f.insurance_section) in terminology()["sections"]
            for rr in rows
            for f, _ in rr
        ):
            return (
                "not_comparable",
                "Section-specific suspension wording needs a scope review.",
            )
        return ("same" if a == b else "different"), (
            f"The stated base suspension clocks are {a} and {b}, respectively. "
            "Instalment frequency, extensions and actual payment circumstances can qualify these terms."
        )
    if concept == "notification_deadline":
        clocks = [r[0][0].deadline for r in rows]
        left, right = clocks
        if (
            not left
            or not right
            or (left.unit, left.day_type) != (right.unit, right.day_type)
            or any(len({f.deadline for f, _ in rr}) != 1 for rr in rows)
        ):
            return (
                "not_comparable",
                "The time units, day-count conventions or obligations differ.",
            )
        if (
            left.recipients != right.recipients
            and not set(left.recipients) & set(right.recipients)
            and "not_stated_in_wording" not in (*left.recipients, *right.recipients)
        ):
            return "not_comparable", "The notices are directed to different recipients."
        periods = f"{a} {left.unit} from {' or '.join(left.triggers)} versus {b} {right.unit} from {' or '.join(right.triggers)}."
        if left.triggers != right.triggers:
            if set(left.triggers) & set(right.triggers):
                difference = abs(left.quantity - right.quantity)
                return (
                    "conditional_difference",
                    periods
                    + f" On the shared trigger the nominal durations differ by {difference} {left.unit}.",
                )
            return (
                "conditional_difference",
                periods
                + " The durations are stated against separate starting conditions.",
            )
        return (
            "same" if a == b else "different"
        ), periods + " This compares the base notice periods."
    if concept in {"interruption_trigger", "coverage_dependency"}:
        purchases = [
            any(f.interruption.purchase_requirement for f, _ in rr) for rr in rows
        ]
        if concept == "coverage_dependency" and purchases[0] != purchases[1]:
            return (
                "conditional_difference",
                "Both grants require an indemnifiable property loss. An express purchase requirement was extracted for one underlying section; the other grant does not establish customer activation.",
            )
        return (
            ("same" if a == b else "different"),
            f"The baseline triggers are {a} and {b}. Direct-payment exceptions and insured locations qualify the grants.",
        )
    if concept == "indemnity_basis":
        return (
            ("same" if a == b else "different"),
            f"The measurement methods are {a} and {b}, respectively. The amounts depend on the schedule and actual loss.",
        )
    if concept in {"waiting_period", "indemnity_period", "coverage_duration"}:
        terms = [f.interruption for rr in rows for f, _ in rr]
        if (
            all(t.period_quantity is not None for t in terms)
            and len({t.period_unit for t in terms}) == 1
        ):
            return (
                ("same" if a == b else "different"),
                f"The stated {concept.replace('_', ' ')} values are {a} and {b} {terms[0].period_unit}.",
            )
    if concept in {"waiting_period", "indemnity_period"}:
        return (
            "insufficient_evidence",
            "The period provisions are documented; their numerical duration and applicable conditions cannot both be established on equivalent terms.",
        )
    if concept == "coverage_basis":
        if any(f.applicability != "product_wording" for rr in rows for f, _ in rr):
            return "not_comparable", "A grant belongs to a conditional guarantee."
        return (
            "same" if a == b else "different"
        ), f"The product-level event grants are {a} and {b}, respectively." + (
            " The all-risks wording expressly preserves exclusions."
            if "all_risks" in {a, b}
            else ""
        )
    if concept == "risk_treatment":
        if any(
            v == "automatically_included" and f.applicability != "product_wording"
            for rr in rows
            for f, v in rr
        ):
            return (
                "not_comparable",
                "The inclusion itself belongs to a conditional provision.",
            )
        if {a, b} == {"automatically_included", "express_activation_required"}:
            return (
                "conditional_difference",
                "One guarantee is automatically included. The other requires express activation.",
            )
        if "listed_event" in {a, b} and "express_activation_required" in {a, b}:
            return (
                "insufficient_evidence",
                "An event list alone does not establish automatic activation.",
            )
        if any(
            f.related_exceptions or f.related_exclusions or f.applicable_conditions
            for rr in rows
            for f, _ in rr
        ) and {a, b} != {"express_activation_required"}:
            return (
                "not_comparable",
                "The named risk has qualifications whose equivalence is unresolved.",
            )
        return (
            "same" if a == b else "different"
        ), f"The explicit treatments are {a} and {b}, respectively."
    return (
        "insufficient_evidence",
        "The requested attribute has no supported comparison rule.",
    )


def comparison_qualifiers(concept, side, base, facts, ledger):
    """Keep supplemental provisions within the same edition and governing subject."""
    for fact in facts:
        if (fact.doc_id, fact.edition) != (side.doc_id, side.edition):
            continue
        if concept == "premium_suspension":
            if fact.fact_type == "premium_extension" and any(
                f.insurance_section == fact.insurance_section
                and f.article in {m[1] for m in REFERENCE.finditer(fact.wording)}
                for f in base
            ):
                yield fact
            continue
        if concept == "notification_deadline":
            if (
                fact.fact_type == "deadline_extension"
                and fact.deadline
                and any(
                    (item.article, item.subclause) in fact.deadline.targets
                    for item in base
                )
            ):
                yield fact
            continue
        if (
            fact.insurance_section not in side.sections
            or section_key(fact.insurance_section) != "business interruption"
        ):
            continue
        ev = ledger[fact.governing_evidence_id]
        if (
            concept == "indemnity_basis"
            and fact.fact_type == "indemnity_formula"
            and fact.normalized_value in side.values
            and any(
                guarantee_context(ev)
                == guarantee_context(ledger[b.governing_evidence_id])
                for b in base
            )
        ):
            yield fact
        if (
            concept in {"interruption_trigger", "coverage_dependency"}
            and fact.fact_type == "payment_qualification"
            and not fact.activation_conditions
        ):
            cites_grant = any(
                link.evidence_id in side.evidence_ids
                and link.relation.startswith("explicit reference")
                for link in ev.related_evidence
            )
            names_section = any(
                item.interruption
                and item.interruption.referenced_section
                and normalized(item.interruption.referenced_section)
                in normalized(ev.heading_path)
                for item in base
            )
            if cites_grant or names_section:
                yield fact


def compare_products(
    query: Query,
    docs: list[Document],
    facts: list[ContractFact],
    evidence: list[Evidence],
) -> tuple[list[ProductComparison], list[ProvisionRelationship]]:
    ledger = {e.evidence_id: e for e in evidence}
    for f in facts:
        validate_fact(f, ledger)
    rels = relationships(facts, ledger)
    indexed = {}
    payment_tasks = premium.TASKS.intersection(query.investigations)
    payment_types = []
    if "premium_suspension" in payment_tasks:
        payment_types.extend(("premium_suspension", "premium_extension"))
    if "instalment_pricing" in payment_tasks:
        payment_types.extend(("instalment_option", "instalment_loading"))
    for f in facts:
        if payment_tasks:
            if f.fact_type in payment_types:
                key = ("premium payment", f.fact_type, f.concept, f.doc_id, f.edition)
                indexed.setdefault(key, []).append((f, f.normalized_value))
            continue
        keyed = keys_for(f)
        if keyed:
            (concept, guarantee), value = keyed
            context = guarantee_context(ledger[f.governing_evidence_id])
            if concept == "risk_treatment" and f.fact_type == "exclusion":
                heading = normalized(title(ledger[f.governing_evidence_id]))
                if heading not in {
                    "esclusioni",
                    "exclusions",
                    "le esclusioni della copertura assicurativa",
                }:
                    context = " / ".join(filter(None, (context, heading)))
            if context:
                guarantee += " / " + context
            indexed.setdefault(
                (
                    section_key(f.insurance_section),
                    concept,
                    guarantee,
                    f.doc_id,
                    f.edition,
                ),
                [],
            ).append((f, value))
    sections = ["premium payment"] if payment_tasks else list(query.sections)
    if "fire" in sections and "property damage" in sections:
        sections.remove("property damage")
    sections = sections or sorted({k[0] for k in indexed}) or ["unspecified"]
    rows = []
    for left, right in combinations(docs, 2):
        for scope in sections:
            targets = []
            topics = set(query.topics)
            if topics & {"notification", "deadline"}:
                targets.append(("notification_deadline", "claims notice"))
            for topic, kind in (
                ("waiting period", "waiting_period"),
                ("indemnity period", "indemnity_period"),
            ):
                if (
                    scope == "business interruption"
                    and topic in topics
                    and "trigger" not in topics
                ):
                    targets.append((kind, "insured interruption"))
            if "trigger" in topics:
                targets.extend(
                    (k, "insured interruption")
                    for k in (
                        "interruption_trigger",
                        "coverage_dependency",
                        "waiting_period",
                        "indemnity_period",
                    )
                )
            if "indemnity formula" in topics or (
                scope == "business interruption" and "indemnity" in query.terms
            ):
                targets.append(("indemnity_basis", "insured interruption"))
            if topics & {
                "basic coverage",
                "coverage scope",
                "all risks",
                "named perils",
            }:
                targets.append(("coverage_basis", "section grant"))
            # A broad coverage question compares the governing architecture.
            # A risk/limit question also considers the matching named attributes.
            eligible = sorted(
                {
                    (c, g)
                    for s, c, g, d, ed in indexed
                    if s == scope
                    and (d, ed)
                    in {(left.doc_id, left.edition), (right.doc_id, right.edition)}
                }
            )
            attributes = []
            if topics & {"optional cover", "exclusions", "exceptions"}:
                attributes.append("risk_treatment")
            if "limit" in topics:
                attributes.append("coverage_limit")
            if topics & {"deductible", "percentage excess"}:
                attributes.append("deductible_or_excess")
            for attr in attributes:
                targets.extend(
                    [key for key in eligible if key[0] == attr]
                    or [(attr, "unspecified")]
                )
            if payment_tasks:
                targets = [
                    key
                    for kind in payment_types
                    for key in (
                        [k for k in eligible if k[0] == kind]
                        or [(kind, "payment terms")]
                    )
                ]
            elif not targets:
                targets = eligible
            for concept, guarantee in targets or [
                ("requested_attribute", "unspecified")
            ]:
                pair = [
                    indexed.get((scope, concept, guarantee, d.doc_id, d.edition), [])
                    for d in (left, right)
                ]
                sides = tuple(
                    make_side(d, r, rels, ledger)
                    for d, r in zip((left, right), pair, strict=True)
                )
                outcome, why = decide(concept, pair, sides)
                if payment_tasks and outcome in {
                    "insufficient_evidence",
                    "not_comparable",
                }:
                    inputs = " ".join(
                        f"{s.product}: {', '.join(s.values)}."
                        if s.values
                        else f"{s.product}: no matching term established in the retrieved passages."
                        for s in sides
                    )
                    why += " " + inputs
                gaps = (
                    [why]
                    if outcome in {"insufficient_evidence", "not_comparable"}
                    else []
                )
                if any(s.schedule_parameters or s.activation_evidence for s in sides):
                    gaps.append(
                        "Customer-specific values or activation require the policy schedule."
                    )
                qualified = []
                for side, rr in zip(sides, pair, strict=True):
                    base = [f for f, _ in rr]
                    extra = list(
                        comparison_qualifiers(concept, side, base, facts, ledger)
                    )
                    for f in extra:
                        if f.fact_type == "premium_extension":
                            condition = (
                                "express recall in the policy schedule is required"
                                if f.activation_conditions
                                else "applicability requires review"
                            )
                            gaps.append(
                                f"{side.product}: {f.normalized_value}; {condition}."
                            )
                        if f.fact_type == "deadline_extension":
                            wording = (
                                "The extension doubles this base period"
                                if f.normalized_value == "double_stated_period"
                                else f"The extended period is {f.deadline.quantity} {f.deadline.unit}"
                            )
                            status = (
                                "subject to schedule activation."
                                if f.review_status == "established"
                                else "subject to confirmation of its applicability."
                            )
                            gaps.append(f"{side.product}: {wording}, {status}")
                    qualified.append(
                        replace(
                            side,
                            qualification_fact_ids=tuple(f.fact_id for f in extra),
                            condition_evidence=unique(
                                e for f in extra for e in f.supporting_evidence_ids
                            ),
                            activation_evidence=unique(
                                (
                                    *side.activation_evidence,
                                    *(
                                        e
                                        for f in extra
                                        for e in f.activation_conditions
                                    ),
                                )
                            ),
                        )
                    )
                sides = tuple(qualified)
                key = [
                    scope,
                    concept,
                    guarantee,
                    [(s.doc_id, s.edition, s.fact_ids) for s in sides],
                ]
                cid = "cmp-" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]
                rows.append(
                    ProductComparison(
                        cid, concept, scope, guarantee, sides, outcome, why, tuple(gaps)
                    )
                )
    return rows, rels

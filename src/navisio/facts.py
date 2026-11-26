"""Conservative Italian wording rules applied to the verified retrieval ledger."""

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import replace

from .adapter import DataError
from .contract import REFERENCE, references
from .models import ContractFact, Evidence, FactType, PotentialConflict
from .subclauses import group_rule, restricted_reference

ITEM = re.compile(r"(?ms)^[a-z]\)\s+.*?(?=^[a-z]\)\s+|\Z)")
EVENT_TITLE = re.compile(r"^(?:gli |i )?(?:eventi|rischi) assicurati$", re.IGNORECASE)
SCOPE_TITLE = re.compile(
    r"^(?:oggetto (?:dell.assicurazione|della garanzia)|garanzia (?:di )?base|eventi assicurati|gli eventi assicurati)$",
    re.IGNORECASE,
)
ENUMERATED = re.compile(
    r"^(?:è assicurato l.indennizzo|la (?:compagnia|società) indennizza|sono assicurati i danni)\b[^\n]*?\b(?:conseguenza (?:degli|dei)|causati (?:dagli|dai)) [“\"]?(?:eventi|rischi) (?:assicurati|elencati)",
    re.IGNORECASE,
)
OPEN = re.compile(
    r"^(?:(?:l.impresa|la compagnia|la società) indennizza i danni [^.;\n]{1,130}?"
    r"causati da qualsiasi evento, qualunque ne sia la causa|sono (?:assicurati|coperti) tutti i rischi\b)",
    re.IGNORECASE,
)
ACTIVATION = re.compile(
    r"(?:operant[ei]|valid[ae]|efficac[ei]) solo se (?:espressamente )?richiamat[aei]|ove la garanzia è espressamente richiamata",
    re.IGNORECASE,
)
SCHEDULE = re.compile(
    r"(?:indicat[aeio]|specificat[aeio]) (?:nella scheda di |in )polizza", re.IGNORECASE
)
PARAMETER = r"(?:somm[ae](?: assicurat[ae])?|limit[ei] di indennizzo|franchigi[ae]|scopert[oi]|massimal[ei])"
JOIN = r",? (?:e )?(?:con l'applicazione )?(?:le |gli |dei |degli |delle |i )?"
PARAMETERS = re.compile(rf"\b{PARAMETER}(?:{JOIN}{PARAMETER})*\s*$", re.IGNORECASE)
LIMIT = re.compile(
    r"(?:limite di indennizzo|massimale) per (?P<subject>[\w ’'-]+?):\s*(?P<amount>\d{1,3}(?:\.\d{3})+(?:,\d{2})?|\d+(?:,\d{2})?)\s*(?:euro|€) (?P<basis>per sinistro|per anno assicurativo)\.?",
    re.IGNORECASE,
)


def title(ev: Evidence) -> str:
    return re.sub(
        r"^(?:art\.\s*)?\d+(?:\.\d+)*\s*[-–]?\s*",
        "",
        ev.heading_path.split(">")[-1].strip(),
        flags=re.IGNORECASE,
    )


def stable_id(ev: Evidence, kind: str, concept: str, wording: str) -> str:
    fields = [ev.doc_id, ev.edition, ev.evidence_id, kind, concept, wording]
    return (
        "fact-"
        + hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()[
            :24
        ]
    )


def propose(
    ev: Evidence, kind: FactType, concept: str, wording: str, value=None, **kwargs
):
    return ContractFact(
        stable_id(ev, kind, concept, wording),
        ev.doc_id,
        ev.edition,
        ev.section_heading,
        ev.article,
        ev.pages,
        concept,
        kind,
        value,
        wording,
        ev.evidence_id,
        kwargs.pop("supporting_evidence_ids", (ev.evidence_id,)),
        **kwargs,
    )


def validate_fact(fact: ContractFact, ledger: dict[str, Evidence]) -> None:
    if fact.semantic_verification != "not_checked":
        raise DataError("Rule extraction cannot attest semantic verification")
    refs = (
        *fact.supporting_evidence_ids,
        *fact.related_exclusions,
        *fact.related_exceptions,
        *fact.activation_conditions,
        *fact.applicable_conditions,
    )
    if fact.governing_evidence_id not in fact.supporting_evidence_ids:
        raise DataError("Missing governing evidence in supporting evidence IDs")
    for key in refs:
        ev = ledger.get(key)
        if ev is None or ev.provenance != "provenance_verified":
            raise DataError(f"Missing or unverified fact evidence: {key}")
        if (ev.doc_id, ev.edition, ev.section_heading) != (
            fact.doc_id,
            fact.edition,
            fact.insurance_section,
        ):
            raise DataError(
                f"Fact evidence outside document, edition or section: {key}"
            )
    ev = ledger[fact.governing_evidence_id]
    if (
        ev.pages != fact.pages
        or ev.article != fact.article
        or not fact.wording.strip()
        or fact.wording_field not in {"quote", "heading_path"}
        or fact.wording not in getattr(ev, fact.wording_field)
        or fact.fact_id != stable_id(ev, fact.fact_type, fact.concept, fact.wording)
    ):
        raise DataError(f"Fact source binding mismatch: {fact.fact_id}")

    if fact.review_status == "established":
        supports = [ledger[key] for key in fact.supporting_evidence_ids]
        if not any(
            candidate.fact_id == fact.fact_id
            and candidate.normalized_value == fact.normalized_value
            and candidate.review_status == "established"
            and candidate.numeric_context == fact.numeric_context
            and candidate.subclause == fact.subclause
            and candidate.wording_field == fact.wording_field
            and candidate.supporting_evidence_ids == fact.supporting_evidence_ids
            for candidate in passage_facts(ev, supports)
        ):
            raise DataError(
                f"Established interpretation lacks required wording: {fact.fact_id}"
            )


def event_items(ev: Evidence):
    if EVENT_TITLE.fullmatch(title(ev)) and re.match(r"^[a-z]\) ", ev.quote):
        for match in ITEM.finditer(ev.quote):
            item = match.group().strip()
            if item.endswith((";", ".")):
                yield item


def passage_facts(ev: Evidence, section: list[Evidence]):
    body = ev.quote
    leaf = title(ev)
    paragraph = body.split("\n\n", 1)[0]
    sentence = re.split(r"(?<=\.)\s+(?=[A-ZÈ])", paragraph, maxsplit=1)[0]
    if SCOPE_TITLE.fullmatch(leaf):
        if (
            (grant := OPEN.match(sentence))
            and not re.search(r"\bnon\b", grant[0], re.IGNORECASE)
            and re.search(
                r"(?:salvo quanto (?:espressamente )?escluso|salvo (?:le )?esclusioni|tranne quelli espressamente esclusi)",
                sentence,
                re.IGNORECASE,
            )
        ):
            yield propose(
                ev,
                "coverage_basis",
                "event scope",
                sentence,
                "all_risks",
                interpretation="rule_inference",
            )
        elif (grant := ENUMERATED.match(paragraph)) and not re.search(
            r"\bnon\b", grant[0], re.IGNORECASE
        ):
            lists = [
                p
                for p in section
                if p.heading_path.rpartition(">")[0]
                == ev.heading_path.rpartition(">")[0]
                and list(event_items(p))
            ]
            owners = {p.logical_segment_id for p in lists}
            yield propose(
                ev,
                "coverage_basis",
                "event scope",
                paragraph,
                "named_perils" if len(owners) == 1 else None,
                interpretation="rule_inference",
                review_status="established" if len(owners) == 1 else "needs_review",
                supporting_evidence_ids=(
                    ev.evidence_id,
                    *(p.evidence_id for p in lists if len(owners) == 1),
                ),
            )
    for item in event_items(ev):
        yield propose(
            ev,
            "insured_event",
            "listed event",
            item,
            item.split(")", 1)[1].strip().rstrip(";."),
            subclause=item[0],
        )
    if re.match(
        r"(?:sono esclusi i danni|esclusioni\b|le esclusioni\b)", leaf, re.IGNORECASE
    ) and (
        re.match(r"[a-z]\) ", body)
        or re.match(
            r"(?:l.impresa non è obbligata|sono (?:sempre )?esclusi)",
            body,
            re.IGNORECASE,
        )
    ):
        # Keep the full retrieved provision, including exceptions and sublists.
        yield propose(ev, "exclusion", "excluded damage in this provision", body)
    derogation = re.compile(
        r"^(?:in caso di [^,]+, )?(?:a|in) (?:parziale )?deroga\b", re.IGNORECASE
    )
    clauses = [(None, body)]
    clauses.extend((m[0][0], m[0].strip()) for m in ITEM.finditer(body))
    for letter, wording in clauses:
        opening = wording[2:].lstrip() if letter else wording
        if derogation.match(opening) and list(references(opening.split("\n\n", 1)[0])):
            yield propose(
                ev,
                "exception",
                "derogation in this provision",
                wording,
                applicability="contractual_condition",
                subclause=letter,
            )
    if (
        (ACTIVATION.search(leaf) or ACTIVATION.search(paragraph))
        and not re.search(r"\bnon\b", leaf + " " + paragraph, re.IGNORECASE)
        and re.search(r"garanzi[ae]", leaf + " " + paragraph, re.IGNORECASE)
        and re.search(r"polizza", leaf + " " + paragraph, re.IGNORECASE)
    ):
        yield propose(
            ev,
            "optional_guarantee",
            leaf,
            paragraph if ACTIVATION.search(paragraph) else leaf,
            "express_activation_required",
            wording_field="quote" if ACTIVATION.search(paragraph) else "heading_path",
            activation_conditions=(ev.evidence_id,),
            dependencies=("policy_schedule",),
            applicability="contractual_condition",
            customer_applicability="unknown",
        )
    # Initial insurer notice only. Other recipients and unrelated time windows
    # in the same article (e.g. police reports) have a different subject.
    if re.fullmatch(
        r"Obblighi|Denuncia (?:di|del) Sinistro", leaf, re.IGNORECASE
    ) and re.search(r"\bdeve\s*:", body[:180], re.IGNORECASE):
        notice = re.search(
            r"(?P<label>\b[a-z]\)|\b\d+\.|•) (?P<action>presentare (?:per iscritto la )?denuncia (?:di|del) Sinistro|darne avviso all.Intermediario assicurativo)"
            r"(?P<recipient>[^;:.\n]{0,130}?)\s*entro (?P<count>\d+|tre|cinque) giorni "
            r"(?P<clock>(?:dall.evento o )?da quando ne ha avuto (?:altrimenti )?conoscenza)"
            r"(?=;|\.| ai sensi)",
            body,
            re.IGNORECASE,
        )
        if notice and not re.search(
            r"autorità|polizia|giudiziari", notice["recipient"], re.IGNORECASE
        ):
            count = {"tre": "3", "cinque": "5"}.get(
                notice["count"].lower(), notice["count"]
            )
            clock = (
                "event_or_knowledge"
                if notice["clock"].lower().startswith("dall")
                else "knowledge"
            )
            yield propose(
                ev,
                "notification_deadline",
                "initial insurer notice",
                notice[0],
                count,
                numeric_context=("days", clock),
                subclause=notice["label"].rstrip(".)"),
            )
    for group, statement in group_rule(body):
        yield propose(
            ev,
            "optional_guarantee",
            group,
            statement,
            "express_activation_required",
            activation_conditions=(ev.evidence_id,),
            dependencies=("policy_schedule",),
            applicability="contractual_condition",
            customer_applicability="unknown",
        )
    automatic = re.fullmatch(
        r"La garanzia (.+?) è (?:sempre operante|automaticamente inclusa)\.",
        body.strip(),
        re.IGNORECASE,
    )
    if automatic:
        yield propose(
            ev, "guarantee_activation", automatic[1], body, "automatically_included"
        )
    for match in SCHEDULE.finditer(sentence):
        params = PARAMETERS.search(sentence[: match.start()])
        if params:
            yield propose(
                ev,
                "schedule_parameter",
                params.group().strip(),
                sentence,
                schedule_parameters=(params.group().strip(),),
                dependencies=("policy_schedule",),
                applicability="schedule_required",
                customer_applicability="unknown",
            )
    # Accept standalone, explicitly scoped EUR limits only. Preserve period and
    # subject in the conflict key. Examples, formulas and prose remain evidence.
    # Compare nominal limits only when the same statement specifies the
    # valuation form, payment basis, activation and retained share.
    terms = re.fullmatch(
        r"(.+?\.) Garanzia sempre operante a (primo rischio assoluto|valore intero), senza franchigia né scoperto\.",
        body.strip(),
        re.IGNORECASE,
    )
    limit = LIMIT.fullmatch(terms[1] if terms else body.strip())
    if limit and not re.search(
        r"esempio|deroga|facoltativ|opzional|solo se", ev.heading_path, re.IGNORECASE
    ):
        amount = limit["amount"].replace(".", "").replace(",", ".")
        euros, _, cents = amount.partition(".")
        yield propose(
            ev,
            "coverage_limit",
            f"{limit['subject'].casefold()} / EUR / {limit['basis'].casefold()}",
            body,
            f"{int(euros)}.{cents or '00'}",
            numeric_context=(
                "EUR",
                limit["basis"].lower(),
                terms[2].lower(),
                "always_active",
                "no_deductible_or_excess",
            )
            if terms
            else ("EUR", limit["basis"].lower()),
        )


def extract_facts(evidence: list[Evidence]):
    ledger = {ev.evidence_id: ev for ev in evidence}
    sections = defaultdict(list)
    for ev in evidence:
        sections[ev.doc_id, ev.edition, ev.section_heading].append(ev)
    results = []
    for section in sections.values():
        local = [f for ev in section for f in passage_facts(ev, section)]
        for fact in local:
            ev = ledger[fact.governing_evidence_id]
            exclusions, exceptions, conditions = [], [], []
            parameters = tuple(
                dict.fromkeys(
                    p
                    for f in local
                    if f.governing_evidence_id == ev.evidence_id
                    and f.fact_type == "schedule_parameter"
                    for p in f.schedule_parameters
                )
            )
            activation = fact.activation_conditions
            conditional_branch = re.search(
                r"garanzi[ae] (?:opzional|facoltativ)", ev.heading_path, re.IGNORECASE
            )
            express_branch = ACTIVATION.search(ev.heading_path)
            if express_branch:
                activation = (ev.evidence_id,)
            if (
                parameters
                or conditional_branch
                or express_branch
                or fact.fact_type in {"optional_guarantee", "exception"}
            ):
                conditions.append(ev.evidence_id)
            if fact.fact_type == "insured_event" and re.search(
                r"purché|salvo|esclus|a condizione", fact.wording, re.IGNORECASE
            ):
                conditions.append(ev.evidence_id)
            for other in local:
                source = ledger[other.governing_evidence_id]
                if (
                    other.fact_type == "coverage_basis"
                    and fact.fact_type == "insured_event"
                    and ev.evidence_id in other.supporting_evidence_ids
                ):
                    conditions.append(source.evidence_id)
                if source == ev:
                    continue
                linked = any(
                    link.evidence_id == source.evidence_id
                    and link.relation.startswith("explicit reference")
                    and set(references(link.relation)) & set(references(fact.wording))
                    for link in ev.related_evidence
                )
                # Letter-specific links live in the scoped relationship ledger.
                narrow_ref = any(
                    restricted_reference(fact.wording, m.end())
                    for m in REFERENCE.finditer(fact.wording)
                )
                if (
                    other.fact_type == "exclusion"
                    and not narrow_ref
                    and (
                        linked
                        or (
                            fact.fact_type in {"insured_event", "coverage_basis"}
                            and (
                                "esclusioni valide per tutte le garanzie"
                                in source.heading_path.casefold()
                                or (
                                    fact.normalized_value == "all_risks"
                                    and ev.heading_path.rpartition(">")[0]
                                    == source.heading_path.rpartition(">")[0]
                                    and title(source).casefold()
                                    in {
                                        "esclusioni",
                                        "le esclusioni della copertura assicurativa",
                                        "esclusioni della sezione",
                                    }
                                )
                            )
                        )
                    )
                ):
                    exclusions.append(source.evidence_id)
                if (
                    fact.fact_type
                    in {"exclusion", "coverage_basis", "optional_guarantee"}
                    and other.fact_type == "exception"
                    and not any(
                        restricted_reference(other.wording, m.end())
                        for m in REFERENCE.finditer(other.wording.split("\n\n")[0])
                    )
                    and ev.article in references(source.quote.split("\n\n")[0])
                    and any(
                        link.evidence_id == ev.evidence_id
                        and link.relation.startswith("explicit reference")
                        for link in source.related_evidence
                    )
                ):
                    exceptions.append(source.evidence_id)
            applicability = fact.applicability
            if (
                conditional_branch or express_branch
            ) and applicability == "product_wording":
                applicability = "contractual_condition"
            schedule_needed = bool(
                parameters
                or (express_branch and "polizza" in ev.heading_path.casefold())
            )
            review = fact.review_status
            if fact.fact_type == "exception" and not any(
                link.relation.startswith("explicit reference")
                and ledger.get(link.evidence_id) in section
                and ledger[link.evidence_id].article
                in references(fact.wording.split("\n\n", 1)[0])
                for link in ev.related_evidence
            ):
                review = "needs_review"
            fact = replace(
                fact,
                activation_conditions=activation,
                applicability=applicability,
                review_status=review,
                applicable_conditions=tuple(dict.fromkeys(conditions)),
                schedule_parameters=parameters,
                dependencies=("policy_schedule",)
                if schedule_needed
                else fact.dependencies,
                customer_applicability="unknown"
                if schedule_needed or conditional_branch or express_branch
                else fact.customer_applicability,
                related_exclusions=tuple(dict.fromkeys(exclusions)),
                related_exceptions=tuple(dict.fromkeys(exceptions)),
            )
            validate_fact(fact, ledger)
            results.append(fact)
    return list({f.fact_id: f for f in results}.values())


def detect_conflicts(facts: list[ContractFact]) -> list[PotentialConflict]:
    groups = defaultdict(list)
    for fact in facts:
        if (
            fact.fact_type == "coverage_limit"
            and fact.applicability == "product_wording"
        ):
            groups[
                fact.doc_id,
                fact.edition,
                fact.insurance_section,
                fact.concept,
                fact.numeric_context,
            ].append(fact)
    conflicts = []
    for (doc, edition, section, concept, _context), group in groups.items():
        if len({f.normalized_value for f in group}) > 1:
            conflicts.append(
                PotentialConflict(
                    concept,
                    doc,
                    edition,
                    section,
                    tuple(f.fact_id for f in group),
                    tuple(dict.fromkeys(f.governing_evidence_id for f in group)),
                )
            )
    return conflicts

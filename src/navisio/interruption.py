"""Deterministic readings of affirmative interruption clauses in their own section."""

import re

from .models import InterruptionTerms
from .retrieval import terminology, words

FLAGS = re.IGNORECASE
PROPERTY = re.compile(
    r"sezione\s+(?:\d+\s*)?[“\"]?(?:incendio(?: e danni ai beni|\s*-\s*all risks)?|danni ai beni|danni materiali)[”\"]?",
    FLAGS,
)
PAYMENT = re.compile(
    r"(?:non dia luogo ad indennizzo diretto|non sarà applicata la condizione che subordina l.indennizzabilità)",
    FLAGS,
)
SCHEDULE = re.compile(
    r"(?:indicat\w*|riportat\w*) (?:sulla |nella |in )(?:scheda di )?polizza", FLAGS
)


def in_bi(section):
    text = " " + " ".join(words(section)) + " "
    return any(
        " " + " ".join(words(alias)) + " " in text
        for alias in terminology()["sections"]["business interruption"]
    )


def retrieval_roles(chunk):
    body = chunk.text
    roles = []
    if PROPERTY.search(body) and re.search(
        r"(?:sia |sinistro )indennizzabile", body, FLAGS
    ):
        roles.append("underlying_loss")
    if re.search(
        "evento risarcibile che abbia colpito la garanzia aggiuntiva", body, FLAGS
    ):
        roles.append("optional_dependency")
    if PAYMENT.search(body):
        roles.append("direct_payment")
    if re.search(
        r"periodo di franchigia|franchigia temporale|garanzia decorre dal", body, FLAGS
    ):
        roles.append("time_deductible")
    if re.search(
        r"periodo di indennizzo.{0,15}il periodo|fino al numero massimo di giorni",
        body,
        FLAGS,
    ):
        roles.append("benefit_period")
    if re.search(
        r"rapporto tra la percentuale di fatturato|si calcola la differenza tra",
        body,
        FLAGS,
    ):
        roles.append("measurement")
    return roles


METHODS = {
    "contribution_margin": r"perdita (?:di|del) margine di contribuzione",
    "gross_profit_loss": r"perdita (?:di|del) (?:profitto lordo|utile lordo|margine lordo)",
    "revenue_loss": r"perdita (?:di |del )?(?:fatturato|ricavi)",
    "fixed_daily_allowance": r"diaria fissa|indennità giornaliera fissa",
    "additional_operating_expenses": r"(?:le )?(?:spese supplementari|spese straordinarie|maggiori costi di esercizio)",
    "lump_sum": r"indennizzo (?:in unica soluzione a forfait|forfettario in unica soluzione)",
}


def extract(ev, propose):
    if not in_bi(ev.section_heading):
        return
    text = ev.quote
    heading = ev.heading_path.split(">")[-1]
    # Exclusions may contain a negated description of the same payment basis.
    if re.search(r"esclusion|cosa non assicuriamo", heading, FLAGS):
        m = re.search(r"periodo di franchigia indicato in polizza", text, FLAGS)
        if m:
            yield propose(
                ev,
                "waiting_period",
                "time deductible",
                m[0],
                "schedule_defined",
                interruption=InterruptionTerms(measurement_basis=m[0]),
                dependencies=("policy_schedule",),
                schedule_parameters=(m[0],),
                customer_applicability="unknown",
            )
        return

    def fact(kind, concept, value, wording, **fields):
        return propose(
            ev,
            kind,
            concept,
            wording,
            value,
            interruption=InterruptionTerms(**fields),
            activation_conditions=(ev.evidence_id,)
            if fields.get("purchase_requirement")
            else (),
            dependencies=("policy_schedule",),
            customer_applicability="unknown",
            schedule_parameters=tuple(m[0] for m in SCHEDULE.finditer(wording)),
        )

    if re.search(
        r"(?:non (?:sono assicurati|indennizza|opera)|a titolo di esempio)",
        text[:220],
        FLAGS,
    ):
        return
    target = PROPERTY.search(text)
    requirement = re.search(
        r"(?:sia |sinistro |evento )(?:indennizzabile|risarcibile) a termini della ",
        text,
        FLAGS,
    )
    required_section = PROPERTY.match(text, requirement.end()) if requirement else None
    if required_section and re.search(
        r"(?:sono assicurati|la compagnia indennizza|la garanzia opera)",
        text,
        FLAGS,
    ):
        purchase = re.match(
            r"[”\"]?\s*,?\s*(purché acquistata|se acquistata|se attivata)",
            text[required_section.end() :],
            FLAGS,
        )
        detail = {
            "referenced_section": required_section[0],
            "purchase_requirement": purchase[1] if purchase else None,
        }
        yield fact(
            "coverage_dependency",
            "underlying section",
            "indemnifiable_property_loss",
            text,
            **detail,
        )
        yield fact(
            "business_interruption_trigger",
            "interruption cause",
            "indemnifiable_property_loss",
            text,
            **detail,
        )
    elif re.search(
        r"(?:la garanzia opera|la compagnia indennizza).*?interruzione.*?(?:causata da|conseguente a) danni materiali (?:diretti )?assicurati",
        text,
        FLAGS,
    ):
        yield fact(
            "business_interruption_trigger",
            "interruption cause",
            "insured_physical_damage",
            text,
        )
    if (
        re.search(
            r"evento risarcibile che abbia colpito la garanzia aggiuntiva", text, FLAGS
        )
        and target
    ):
        yield fact(
            "coverage_dependency",
            "named extension",
            "underlying_additional_guarantee",
            text,
            referenced_section=target[0],
            qualifications=(ev.heading_path,),
        )
    if PAYMENT.search(text):
        # Retain all enumerated reasons and exceptions, including the leasing case.
        yield fact(
            "payment_qualification",
            "direct payment",
            "payment_not_always_required",
            text,
            qualifications=(text,),
        )
    periods = re.search(
        r"(?:Periodo di indennizzo E. il periodo|L.indennità è corrisposta per il tempo|Il periodo di indennizzo è di )[^\n]+",
        text,
        FLAGS,
    )
    duration = re.search(
        r"(?:La copertura|L.assicurazione) (?:ha durata di|è prestata per) (\d+) (giorni|mesi|anni)\.",
        text,
        FLAGS,
    )
    if duration:
        yield fact(
            "coverage_duration",
            "coverage term",
            duration[1],
            duration[0],
            period_quantity=int(duration[1]),
            period_unit=duration[2].lower(),
        )
    if periods:
        amount = re.fullmatch(
            r"Il periodo di indennizzo è di (\d+) (giorni|mesi|anni)\.?",
            periods[0],
            FLAGS,
        )
        yield fact(
            "indemnity_period",
            "benefit period",
            amount[1]
            if amount
            else ("schedule_maximum" if SCHEDULE.search(periods[0]) else periods[0]),
            periods[0],
            measurement_basis=periods[0],
            period_quantity=int(amount[1]) if amount else None,
            period_unit=amount[2].lower() if amount else None,
        )
    wait = re.search(
        r"(?:La garanzia decorre dal|La franchigia temporale è di )[^\n]+", text, FLAGS
    )
    if wait:
        amount = re.fullmatch(
            r"La franchigia temporale è di (\d+) (giorni|ore)\.?", wait[0], FLAGS
        )
        yield fact(
            "waiting_period",
            "time deductible",
            amount[1] if amount else "specified_time_condition",
            wait[0],
            qualifications=(wait[0],),
            period_quantity=int(amount[1]) if amount else None,
            period_unit=amount[2].lower() if amount else None,
        )
    # The subject of the grant must be the loss/method. A list of covered costs
    # within a daily allowance is not another primary indemnity method.
    grant = re.search(
        r"(?:la compagnia|l.impresa) (?:indennizza|corrisponde|rimborsa)\b", text, FLAGS
    )
    if grant:
        sentence = text[grant.start() :].split(".", 1)[0]
        for method, pattern in METHODS.items():
            if re.search(pattern, sentence, FLAGS) and not re.search(
                r"\bnon\b|esclus[ioa]", sentence, FLAGS
            ):
                yield fact(
                    "indemnity_basis",
                    "primary method",
                    method,
                    text,
                    measurement_basis=sentence,
                    limits=tuple(
                        m[0]
                        for m in re.finditer(
                            r"entro il limite [^,;.]+", sentence, FLAGS
                        )
                    ),
                )
                break
    component = re.search(
        r"(?:Rientrano nella quota indennitaria giornaliera|relativamente all.aumento dei costi della produzione:)[^\n]+",
        text,
        FLAGS,
    )
    if component and re.search(
        r"spese (?:straordinarie|supplementari) documentate", component[0], FLAGS
    ):
        yield fact(
            "indemnity_basis",
            "expense component",
            "additional_operating_expenses",
            component[0],
            measurement_basis=component[0],
        )
    literal = re.search(r"(?m)^Indennizzo = ([\w +*/×()−-]+)$", text)
    if literal:
        yield fact(
            "indemnity_formula",
            "stated expression",
            "literal_expression",
            literal[0],
            formula=literal[0],
            formula_expressions=(literal[0],),
            parameters=tuple(dict.fromkeys(re.findall(r"[^\W\d_]+", literal[1]))),
        )
    daily = re.search(
        r"misura massima della somma giornaliera.*?rapporto tra la percentuale di fatturato annuo.*? e il numero di giorni annui[^.]*\.",
        text,
        FLAGS,
    )
    if daily:
        params = re.search(
            r"rapporto tra (.+?) e (il numero di giorni annui[^.]+)", daily[0], FLAGS
        )
        limit = re.search(r"non potrà eccedere [^.]+", text, FLAGS)
        yield fact(
            "indemnity_basis",
            "primary method",
            "turnover_based_daily_allowance",
            text,
            measurement_basis=daily[0],
            formula=daily[0],
            parameters=params.groups(),
            limits=(limit[0],) if limit else (),
            qualifications=tuple(text.split("\n\n")[1:]),
        )
    if re.search(r"si calcola la differenza tra", text, FLAGS) and re.search(
        r"margine di contribuzione", text, FLAGS
    ):
        expressions = re.findall(r"\(([^()\n]*(?:=|/)[^()\n]*)\)", text)
        yield fact(
            "indemnity_formula",
            "loss measurement",
            "contribution_margin",
            text,
            formula=text,
            formula_expressions=tuple(expressions),
            parameters=tuple(
                dict.fromkeys(re.findall(r"\b(?:Rv\d+|MdC\d+|ΔRv)\b", text))
            ),
            measurement_basis="contribution_margin",
            limits=tuple(
                m[0]
                for m in re.finditer(
                    r"(?:non potrà|con il limite massimo)[^.]+", text, FLAGS
                )
            ),
        )

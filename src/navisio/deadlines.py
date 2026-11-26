"""Notice obligations; no calendar arithmetic or inferred extension dates."""

import re

from .models import DeadlineTerms

FLAGS = re.IGNORECASE
COUNTS = {
    "uno": 1,
    "due": 2,
    "tre": 3,
    "quattro": 4,
    "cinque": 5,
    "sei": 6,
    "dieci": 10,
    "quindici": 15,
}
DURATION = (
    r"(?P<count>\d+|"
    + "|".join(COUNTS)
    + r") (?P<unit>giorni|ore)(?: (?P<calendar>lavorativi|di calendario|naturali))?"
)
CLOCK = r"(?P<event>dall.evento|dal sinistro|dall.accadimento)?(?P<knowledge>(?: o )?da quando ne ha avuto (?:altrimenti )?conoscenza)?"
NOTICE = re.compile(
    r"(?P<label>\b[a-z]\)|\b\d+\.|•) (?:presentare (?:per iscritto la )?denuncia (?:di|del) Sinistro|darne avviso all.Intermediario assicurativo)(?P<recipient>[^;:.\n]{0,140}?)\s*entro "
    + DURATION
    + " "
    + CLOCK
    + r"(?=;|\.| ai sensi|$)",
    FLAGS,
)
AUTHORITY = re.compile(
    r"(?P<label>\b[a-z]\)) per sinistri (?P<scope>[^;:.]{1,120}?) effettuare, entro "
    + DURATION
    + " "
    + CLOCK
    + r", formale denuncia all.Autorità competente[^;.]*",
    FLAGS,
)
EXTENSION = re.compile(
    r"proroga del termine di denuncia|estensione del termine di denuncia", FLAGS
)
ACTIVATION = re.compile(
    r"seguenti disposizioni.{0,80}solo se espressamente richiamate in scheda di polizza\)\s*Art\.\s*(\d+(?:\.\d+)*)\b",
    FLAGS,
)


def extract(ev, section, propose):
    body = ev.quote
    leaf = ev.heading_path.rsplit(">", 1)[-1]
    if re.search(
        r"(?:Obblighi|Denuncia (?:di|del) Sinistro)\s*$", leaf, FLAGS
    ) and re.search(r"\bdeve\s*:", body[:200], FLAGS):
        for pattern in (NOTICE, AUTHORITY):
            for m in pattern.finditer(body):
                triggers = tuple(
                    key
                    for key, value in (
                        ("event", m["event"]),
                        ("knowledge_of_loss", m["knowledge"]),
                    )
                    if value
                )
                if not triggers:
                    continue
                words = m[0].casefold()
                if pattern == NOTICE and re.search(
                    "autorità|polizia|giudiziari", words
                ):
                    continue
                recipients = []
                if pattern == AUTHORITY:
                    recipients.append("authority")
                else:
                    if re.search("agenzia|intermediario", words):
                        recipients.append("intermediary")
                    if re.search("impresa|compagnia", words):
                        recipients.append("insurer")
                value = (
                    int(m["count"])
                    if m["count"].isdigit()
                    else COUNTS[m["count"].lower()]
                )
                unit = "days" if m["unit"].lower() == "giorni" else "hours"
                day_type = {
                    "lavorativi": "working",
                    "di calendario": "calendar",
                    "naturali": "calendar",
                }.get((m["calendar"] or "").lower(), "unspecified")
                detail = DeadlineTerms(
                    value,
                    unit,
                    day_type,
                    triggers,
                    tuple(recipients) or ("not_stated_in_wording",),
                    m[0],
                )
                yield propose(
                    ev,
                    "notification_deadline",
                    "authority report"
                    if pattern == AUTHORITY
                    else "initial insurer notice",
                    m[0],
                    str(value),
                    deadline=detail,
                    numeric_context=(unit, day_type, " or ".join(triggers)),
                    subclause=m["label"].rstrip(".)"),
                )
    doubling = re.search(
        r"termini (?:temporali )?ivi indicati si intendono raddoppiati", body, FLAGS
    )
    new_duration = re.search(
        r"(?:termine|denuncia)[^.;]{0,100}?(?:prorogato|esteso) a " + DURATION,
        body,
        FLAGS,
    )
    if not EXTENSION.search(leaf) or not (doubling or new_duration):
        return
    targets = []
    for m in re.finditer(
        r"((?:\d+\.\d+)(?:\s*-\s*\d+\.\d+)*)\s+(?:comm[ai]|letter[ae]) ((?:[a-z]\))(?: e [a-z]\))*)",
        body,
        FLAGS,
    ):
        targets.extend(
            (num, letter)
            for num in re.findall(r"\d+\.\d+", m[1])
            for letter in re.findall(r"([a-z])\)", m[2], FLAGS)
        )
    quantity = (
        2
        if doubling
        else int(new_duration["count"])
        if new_duration["count"].isdigit()
        else COUNTS[new_duration["count"].lower()]
    )
    unit = (
        "multiplier"
        if doubling
        else ("days" if new_duration["unit"].lower() == "giorni" else "hours")
    )
    gates = [
        s
        for s in section
        if (a := ACTIVATION.search(s.quote))
        and ev.article
        and ev.article.startswith(a[1] + ".")
    ]
    gate = gates[0] if len(gates) == 1 else None
    inline = re.search(
        r"solo se (?:espressamente )?richiamat[ao] in (?:scheda di )?polizza",
        body,
        FLAGS,
    )
    ids = (ev.evidence_id,) + ((gate.evidence_id,) if gate else ())
    yield propose(
        ev,
        "deadline_extension",
        "notice extension",
        body,
        "double_stated_period" if doubling else "extended_duration",
        deadline=DeadlineTerms(
            quantity, unit, "unspecified", (), (), body, tuple(targets)
        ),
        supporting_evidence_ids=ids,
        activation_conditions=(gate.evidence_id,)
        if gate
        else ((ev.evidence_id,) if inline else ()),
        review_status="established" if (gate or inline) and targets else "needs_review",
        dependencies=("policy_schedule",),
        customer_applicability="unknown",
        applicability="contractual_condition",
    )

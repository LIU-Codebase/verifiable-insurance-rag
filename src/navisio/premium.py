"""Italian premium clauses. Preserve contractual inputs without evaluating a scenario."""

import re

from .deadlines import ACTIVATION
from .models import PremiumTerms

FLAGS = re.IGNORECASE
SUSPENSION = re.compile(
    r"\bSe il Contraente non paga (?:i premi o )?le rate (?:di premio )?successive(?: alla prima)?,\s*l.assicurazione\s+"
    r"(?:rimane|resta|è) sospesa dalle ore (?P<hour>\d{1,2}) del (?P<days>\d+)[°º]?"
    r" giorno (?:successivo alla data di scadenza|dopo quello della scadenza)[^.\n]*[.]",
    FLAGS,
)
EXTENSION = re.compile(
    r"\b(?:il )?termine di (?P<base>\d+) giorni,? fissato per il pagamento delle rate "
    r"di premio successive alla prima,? s.intende elevato a (?P<extended>\d+) giorni\b",
    FLAGS,
)
RESUMPTION = re.compile(
    r"(?:si riattiva|riprende vigore) dalle ore \d+ del giorno del pagamento", FLAGS
)
DUE = re.compile(
    r"Il Contraente deve pagare il Premio alle scadenze (?:indicate|stabilite) (?:in Polizza|nella Scheda di Polizza)\.",
    FLAGS,
)
MODE = re.compile(
    r"\bIl premio può essere pagato in un.unica soluzione oppure frazionato in più rate\.",
    FLAGS,
)
FREQUENCY = r"(?:mensile|bimestrale|trimestrale|quadrimestrale|semestrale|annuale)"
RATE = r"\d+(?:[.,]\d+)?\s*%"
SEP = r"(?:,\s*|\s+[eo]\s+)"
LOADINGS = re.compile(
    rf"(?:Puoi chiedere il |Il )frazionamento (?P<modes>{FREQUENCY}(?:{SEP}{FREQUENCY})*) "
    rf"con una maggiorazione del premio (?P<ordered>rispettivamente )?del "
    rf"(?P<rates>{RATE}(?:{SEP}{RATE})*)\s*\.",
    FLAGS,
)
SINGLE_LOADING = re.compile(
    rf"(?:Per il frazionamento|Per il pagamento) (?P<mode>{FREQUENCY}) "
    rf"(?:è prevista|si applica) una maggiorazione (?:del premio )?del (?P<rate>{RATE})\.",
    FLAGS,
)
PERIOD = re.compile(r"\(Valido solo in caso di frazionamento [^()\n]+\)", FLAGS)
PAYMENT = re.compile(
    r"pagamento del premio|premio.{0,100}(?:semestral|trimestral|mensil)|frazionat[oi] in più rate|frazionamento.{0,100}maggiorazione",
    FLAGS,
)
UNPAID = re.compile(
    r"(?:non paga|mancato pagamento).{0,160}(?:premi|sospes)|proroga del termine di pagamento|(?:premio|premi).{0,100}(?:sospes|mora\b)",
    FLAGS,
)
TASKS = {"premium_suspension", "instalment_pricing"}


def candidates(doc, index, tasks, scores):
    """Prefer numbered contractual wording and keep an extension beside its gate."""
    chunks = list(doc.chunks.values())
    chunks.sort(
        key=lambda c: (
            index.article[c.chunk_id] is None,
            -scores.get(c.chunk_id, 0.0),
            c.pages[0],
            c.chunk_id,
        )
    )
    if "premium_suspension" in tasks:
        for pattern in (SUSPENSION, EXTENSION):
            for chunk in chunks:
                if pattern.search(chunk.text) and index.article[chunk.chunk_id]:
                    yield chunk, "Premium non-payment provision"
                    if pattern is EXTENSION:
                        for parent in chunks:
                            if (
                                (group := activation_group(parent.text))
                                and index.article[chunk.chunk_id].startswith(
                                    group + "."
                                )
                                and parent.heading_path.split(">")[0]
                                == chunk.heading_path.split(">")[0]
                            ):
                                yield (
                                    parent,
                                    "Schedule activation for the numbered payment extension",
                                )
        for chunk in chunks:
            if UNPAID.search(chunk.text) or UNPAID.search(chunk.heading_path):
                yield chunk, "Non-payment or payment extension wording"
    if "instalment_pricing" in tasks:
        for pattern in (LOADINGS, SINGLE_LOADING, MODE, DUE):
            for chunk in chunks:
                if pattern.search(chunk.text):
                    yield chunk, "Premium instalment terms"
        for chunk in chunks:
            if PAYMENT.search(chunk.text) or PAYMENT.search(chunk.heading_path):
                yield chunk, "Payment or instalment provision"


def activation_group(text):
    match = ACTIVATION.search(text)
    return match[1] if match else ""


def extract(ev, section, propose):
    text = ev.quote
    for m in SUSPENSION.finditer(text):
        scope = PERIOD.search(text[: m.start()])
        resume = RESUMPTION.search(m[0])
        yield propose(
            ev,
            "premium_suspension",
            "unpaid subsequent instalment",
            m[0],
            f"{m['days']} days after due date at {m['hour']}:00",
            premium=PremiumTerms(
                suspension_days=int(m["days"]),
                suspension_hour=int(m["hour"]),
                start_event="instalment_due_date",
                resumption_wording=resume[0] if resume else None,
                scope_wording=scope[0] if scope else None,
            ),
            applicability="contractual_condition",
            customer_applicability="unknown",
            numeric_context=(scope[0],) if scope else (),
        )
    for m in EXTENSION.finditer(text):
        gates = tuple(
            e.evidence_id
            for e in section
            if activation_group(e.quote)
            and (ev.article or "").startswith(activation_group(e.quote) + ".")
        )
        yield propose(
            ev,
            "premium_extension",
            "subsequent instalment extension",
            text,
            f"{m['base']} to {m['extended']} days",
            premium=PremiumTerms(
                replaced_days=int(m["base"]), extended_days=int(m["extended"])
            ),
            supporting_evidence_ids=(ev.evidence_id, *gates),
            activation_conditions=gates,
            applicability="contractual_condition",
            dependencies=("policy_schedule",) if gates else (),
            customer_applicability="unknown",
            review_status="established" if gates else "needs_review",
        )
    for m in DUE.finditer(text):
        yield propose(
            ev,
            "premium_due_dates",
            "payment deadlines",
            m[0],
            "policy schedule",
            schedule_parameters=(m[0],),
            dependencies=("policy_schedule",),
            applicability="schedule_required",
            customer_applicability="unknown",
        )
    for m in MODE.finditer(text):
        yield propose(
            ev,
            "instalment_option",
            "payment frequency",
            m[0],
            "single or instalment payment",
        )
    offers = set()
    for wording, mode, rate in loading_terms(text):
        if wording.casefold().startswith("puoi chiedere") and wording not in offers:
            yield propose(
                ev,
                "instalment_option",
                "payment frequency",
                wording,
                "listed instalment plans available on request",
                applicability="contractual_condition",
                customer_applicability="unknown",
            )
            offers.add(wording)
        yield propose(
            ev,
            "instalment_loading",
            mode,
            wording,
            rate,
            premium=PremiumTerms(
                frequency=mode, loading_percent=rate.removesuffix("%").strip()
            ),
            applicability="contractual_condition",
            customer_applicability="unknown",
        )


def starts_sentence(text, start):
    prefix = text[:start].rstrip(" \t")
    return not prefix or prefix[-1] in ".!?\n|"


def loading_terms(text):
    for m in SINGLE_LOADING.finditer(text):
        if starts_sentence(text, m.start()):
            yield m[0], m["mode"].casefold(), m["rate"]
    for m in LOADINGS.finditer(text):
        # Do not turn negated, hypothetical or subordinate wording into an offer.
        if not starts_sentence(text, m.start()):
            continue
        modes = re.findall(FREQUENCY, m["modes"].casefold())
        rates = re.findall(RATE, m["rates"])
        if (
            len(modes) != len(rates)
            or len(set(modes)) != len(modes)
            or (len(modes) > 1 and not m["ordered"])
        ):
            continue
        for mode, rate in zip(modes, rates, strict=True):
            yield m[0], mode, rate

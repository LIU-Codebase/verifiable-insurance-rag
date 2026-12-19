"""Review-only calculations over source-validated premium facts."""

import re
from decimal import ROUND_HALF_UP, Decimal

from navisio.premium import EXTENSION, SUSPENSION

# Accept a single affirmative amendment immediately governing the payment term.
# Any unparsed restriction, additional reference or embedded article fails closed.
AMENDMENT = re.compile(
    r"(?:in|a) (?:parziale )?deroga (?:di quanto previsto dall[’']|all[’']|al )"
    r"art(?:icolo|\.)\s*(?P<article>[0-9]+(?:\.[0-9]+)*)"
    r'(?:\s*[-–]\s*"(?:[\w’\' ]+ e )?pagamento del premio")?'
    r"(?: delle Condizioni Generali di Assicurazione)?[,]?\s+",
    re.IGNORECASE,
)


def governs(rule, ext):
    if (
        ext["review_status"] != "established"
        or len(ext["activation_conditions"]) != 1
        or ext["activation_conditions"][0] not in ext["supporting_evidence_ids"]
        or any(
            not rule[k] or rule[k] != ext[k]
            for k in ("doc_id", "edition", "insurance_section")
        )
        or not rule["article"]
        or not ext["article"]
        or ext["article"] == rule["article"]
        or not SUSPENSION.fullmatch(rule["wording"])
    ):
        return False
    text = ext["wording"].strip().removesuffix(".")
    link = AMENDMENT.match(text)
    if not link or link["article"] != rule["article"]:
        return False
    change = EXTENSION.fullmatch(text, link.end())
    term = ext["premium"]
    return bool(
        change
        and int(change["base"])
        == term["replaced_days"]
        == rule["premium"]["suspension_days"]
        and int(change["extended"]) == term["extended_days"] > term["replaced_days"]
        and term["scope_wording"] in (None, rule["premium"]["scope_wording"])
    )


def number(token, *, money=False):
    """Two fractional digits at most. Rates never infer a grouping convention."""
    if not isinstance(token, str) or len(token) > 20:
        return None
    if re.fullmatch(r"[0-9]{1,10}(?:[.,][0-9]{1,2})?", token):
        return Decimal(token.replace(",", "."))
    # The English annual-base question accepts English grouped whole euros.
    # Require explicit cents for the alternative Italian grouped notation.
    if money and re.fullmatch(
        r"[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2}(?:\.[0-9]{2})?", token
    ):
        return Decimal(token.replace(",", ""))
    if money and re.fullmatch(r"[1-9][0-9]{0,2}(?:\.[0-9]{3}){1,2},[0-9]{2}", token):
        return Decimal(token.replace(".", "").replace(",", "."))
    return None


def augment(question, facts):
    q = question.lower()
    amounts = re.findall(
        r"\bannual base premium (?:is |of )?€([0-9.,]+)(?=\s|$|[?;!])(?!\s+[0-9])", q
    )
    base = (
        number(amounts[0], money=True)
        if len(amounts) == 1 and q.count("€") == 1
        else None
    )
    days = re.findall(
        r"(?<![\d.,-])(\d+) full days after (?:the )?(?:missed )?due date", q
    )
    lines = []
    for doc in sorted({f["doc_id"] for f in facts}):
        rows = [f for f in facts if f["doc_id"] == doc and f.get("premium")]

        def select(kind):
            return [f for f in rows if f["fact_type"] == kind]  # noqa: B023 - called immediately within this iteration

        if base is not None and "total annual premium" in q:
            rates = select("instalment_loading")
            for f in rates:
                freq = f["premium"]["frequency"]
                rate = f["premium"]["loading_percent"]
                percent = number(rate)
                matches = [r for r in rates if r["premium"]["frequency"] == freq]
                if (
                    not freq
                    or percent is None
                    or len(matches) != 1
                    or f["review_status"] != "established"
                ):
                    continue
                total = (base * (1 + percent / 100)).quantize(
                    Decimal(".01"), rounding=ROUND_HALF_UP
                )
                lines.append(
                    f"{doc} {freq} · €{base} × (1 + {rate}%) = €{total:,} annually if requested. [{f['governing_evidence_id']}]"
                )
        if len(days) != 1 or "no payment" not in q or "after paying the first" not in q:
            continue
        rules = select("premium_suspension")
        extensions = select("premium_extension")
        if not rules or any(f["review_status"] != "established" for f in rules):
            continue
        clocks = {
            (
                f["premium"]["suspension_days"],
                f["premium"]["suspension_hour"],
                f["premium"]["start_event"],
                f["premium"]["scope_wording"],
            )
            for f in rules
        }
        if len(clocks) != 1:
            continue
        limit, hour, event, scope = clocks.pop()
        if not limit or hour != 24 or event != "instalment_due_date":
            continue
        branches = [(limit, "base rule", rules[0]["governing_evidence_id"])]
        if len(extensions) == 1 and all(governs(rule, extensions[0]) for rule in rules):
            ext = extensions[0]
            term = ext["premium"]
            branches.append(
                (
                    term["extended_days"],
                    "only if expressly selected in the Schedule, election unknown",
                    ", ".join(
                        [ext["governing_evidence_id"], *ext["activation_conditions"]]
                    ),
                )
            )
        scope = scope or ""
        for threshold, condition, refs in branches:
            state = "suspended" if int(days[0]) >= threshold else "not yet suspended"
            lines.append(
                f"{doc} {scope} · {condition} · after {days[0]} full unpaid days, {state} under this clause alone (24:00 on day {threshold}). [{refs}]"
            )
        if extensions and len(branches) == 1:
            refs = ", ".join(e["governing_evidence_id"] for e in extensions)
            lines.append(
                f"{doc} · proposed extension unresolved. Base rule shown separately, customer applicability unknown. [{refs}]"
            )
    return (
        "\n## Conditional calculations\n\n" + "\n\n".join(lines) + "\n" if lines else ""
    )

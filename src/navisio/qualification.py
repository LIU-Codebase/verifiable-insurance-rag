"""Language cues used for evidence triage. Every label remains provisional."""

import re

from . import premium
from .models import Chunk, Qualification

# More specific heading functions precede the wider coverage vocabulary.
PATTERNS = {
    "optional_guarantee": r"opzional|facoltativ|solo se|espressamente richiamat|specificatamente richiamat",
    "exception": r"derog[ah]|eccezion|salvo che|a meno che|fatta eccezione",
    "exclusion": r"esclusion|esclus[ioa]|non (?:assicuriamo|è assicurato|è obbligata)",
    "insured_events": r"(?:eventi|rischi) assicurati",
    "coverage": r"oggetto dell.assicurazione|cosa assicuriamo|garanzia (?:di )?base|garanzie prestate|sono assicurate|(?<!non )è assicurato|indennizza",
    "deductible": r"franchigi|scopert[oi]",
    "limit": r"massimal|limit[ei] (?:di |d.i |dell.)?indennizzo",
    "definition": r"glossario|definizion",
    "notification_requirement": r"denunci[ae]|avvis[oi] (?:di|del) sinistro",
    "condition": r"condizion|purché|a condizione",
    "indemnity_formula": r"calcolo dell.indennizzo|determinazione del danno",
}
RULES = {key: re.compile(value, re.IGNORECASE) for key, value in PATTERNS.items()}
RULES.update(premium_suspension=premium.UNPAID, instalment_pricing=premium.PAYMENT)
QUALIFIERS = {
    "activation_language": RULES["optional_guarantee"],
    "schedule_reference": re.compile(
        r"scheda di polizza|(?:indicat|richiamat|specificat)\w* in (?:-\s*)?polizza",
        re.IGNORECASE,
    ),
    "schedule_value": re.compile(
        r"(?:somm[ae]|massimal[ei]|limit[ei]|franchigi[ae]|scopert[oi])\b[^.;:\n]{0,100}?(?:indicat|specificat)\w* (?:nella scheda di |in )polizza",
        re.IGNORECASE,
    ),
    "exception_language": RULES["exception"],
    "exclusion_language": RULES["exclusion"],
    "deductible_language": RULES["deductible"],
    "limit_language": RULES["limit"],
}


def labels(text: str) -> tuple[str, ...]:
    return tuple(key for key, pattern in RULES.items() if pattern.search(text))


def qualify(chunk: Chunk, excerpt: str):
    roles = labels(chunk.heading_path.rsplit(">", 1)[-1] + "\n" + excerpt)
    if "definition" in labels(chunk.heading_path.partition(">")[0]):
        roles += ("definition",)
    tags = tuple(
        dict.fromkeys(
            "coverage" if role == "insured_events" else role for role in roles
        )
    )
    cues = []
    for field, value in (("heading_path", chunk.heading_path), ("quote", excerpt)):
        for kind, pattern in QUALIFIERS.items():
            match = pattern.search(value)
            if match:
                # Preserve surrounding wording, including negation, exactly as supplied.
                start = max(
                    0, value.rfind("\n", 0, match.start()) + 1, match.start() - 45
                )
                end = min(len(value), match.end() + 65)
                cues.append(Qualification(kind, field, value[start:end]))
    return tags or ("other",), tuple(cues)

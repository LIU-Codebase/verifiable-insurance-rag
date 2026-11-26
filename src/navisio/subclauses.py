"""Numbered references and their literal letter anchors in upstream text."""

import re

# Accept paragraph labels and the contract form 'per i danni a) ...'.
MARKER = re.compile(r"(?:^|(?<=per i danni ))(?P<letter>[a-z])\)\s", re.MULTILINE)
SUFFIX = re.compile(
    r"""\s*(?:[-–]\s*["“][^"”\n]{1,100}["”]\s*)?,?\s*(?:letter[ae]\s+|lett\.\s*|\(\s*)([a-z])\s*\)""",
    re.IGNORECASE,
)
GROUP = re.compile(r"(?m)^GARANZIE (?:AGGIUNTIVE )?(?:OPZIONALI|FACOLTATIVE)\s*\n")
CALL = re.compile(
    r"(?:sempreché|a condizione che|purché) siano (?:state )?richiamate nella scheda di polizza",
    re.IGNORECASE,
)


def group_rule(body: str):
    for heading in GROUP.finditer(body):
        paragraph = body[heading.end() :].strip().split("\n\n", 1)[0]
        if CALL.search(paragraph) and "seguenti garanzie" in paragraph.casefold():
            yield heading[0].strip(), paragraph


def anchors(text, letter):
    marks = list(MARKER.finditer(text))
    for i, mark in enumerate(marks):
        if mark["letter"] == letter:
            yield (
                mark.start(),
                marks[i + 1].start() if i + 1 < len(marks) else len(text),
            )


def restricted_reference(text, end):
    """Recognize scope qualifiers, including forms we cannot resolve yet."""
    return bool(
        SUFFIX.match(text, end)
        or re.match(
            r'\s*(?:[-–]\s*["“][^"”\n]{1,100}["”]\s*)?,?\s*(?:lett\.|letter[ae]\b|comm[ai]\b|paragraf[oi]\b|\()',
            text[end:],
            re.IGNORECASE,
        )
    )


def scope_restriction(text: str):
    return re.search(
        r"\b(?:limitatamente|esclusivamente|solo) (?:all[’']|alla |al |per (?:la |il ))",
        text,
        re.IGNORECASE,
    )

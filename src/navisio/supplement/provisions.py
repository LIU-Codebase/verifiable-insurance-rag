"""Governing-provision finder: a general, review-only answer layer.

For any question, find the articles in each selected document that govern the
named concepts, and report for each one what the document structure says about
it.  Nothing here interprets a customer's cover; every statement is tied to an
exact source span (``chunk.text[start:end]``).

Signals, all read from the policy text and its segmentation:

* activation: an article inside an optional block (a heading or a block marker
  such as "operanti solo se espressamente richiamate" / "GARANZIE AGGIUNTIVE
  OPZIONALI ... sempreché siano state richiamate nella Scheda di Polizza") or
  preceded by a one-article condition note ("(La presente clausola opera
  qualora ...)");
* derogation: an article that opens "A (parziale) deroga ... articolo X ...
  lettera y" (it buys back or modifies the cited provision);
* exclusion lines: lines of an exclusion article that name the concept;
* figures: day, hour, percentage and euro expressions with their sentence.

The output keeps every finding separate; "optional" means the document says the
provision applies only if selected in the schedule, which a general set cannot
show.
"""

import math
import re
import weakref
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache

from ..engine import evidence_key
from .glossary import concepts

OPEN_BLOCK = re.compile(
    r"GARANZIE AGGIUNTIVE OPZIONALI|\(SEZIONE ACCESSORIA\)"
    r"|sempreché siano state richiamate nella Scheda di Polizza"
    r"|(?:valid[ei]|operanti|operante)[^.()\n]{0,40} solo se (?:espressamente )?richiamat[ae] (?:in|nella) Scheda di Polizza",
    re.IGNORECASE,
)
# Block-closing headings are upper case; the same words in lower case are cross-references.
CLOSE_BLOCK = re.compile(
    r"CONDIZIONI DI OPERATIVIT|NORME IN CASO DI SINISTRO|NORME CHE REGOLANO"
)
HEADING_OPTIONAL = re.compile(
    r"operant[ei] solo se (?:espressamente )?richiamat|opzional|solo se acquistat|facoltativ|sezione accessoria",
    re.IGNORECASE,
)
DEPENDENCY = re.compile(
    r"purché acquistat[ao]", re.IGNORECASE
)  # depends on another purchased section
LOCAL_OPTIONAL = re.compile(
    r"per cui (?:è|sono) stat[ae] acquistat|solo se (?:espressamente )?richiamat"
    r"|sempreché (?:sia|siano) (?:stat[ae] )?richiamat|qualora richiamat",
    re.IGNORECASE,
)
NOTE_TAIL = re.compile(
    r"\((?:La presente (?:clausola|garanzia|condizione)|Valid[oa] |Operante )[^()]{5,300}\)\s*$"
)
DEROGATION = re.compile(r"\b(?:in|a) (?:parziale )?deroga\b", re.IGNORECASE)
DEROGATED_ART = re.compile(
    r"\b(?:articolo|art\.|punto|paragrafo)\s*(?P<art>\d+(?:\.\d+)*)", re.IGNORECASE
)
DEROGATED_LETTER = re.compile(
    r"\b(?:lettere|lettera|lett\.|commi|comma)\s+(?P<letter>[a-z])\)?(?![a-z])|(?<=\) e )(?P<more>[a-z])\)",
    re.IGNORECASE,
)
LETTER_MARK = re.compile(r"(?:^|\n|[.;:]\s|\s)(?P<letter>[a-z])\)\s")


def derogation(text: str) -> dict | None:
    """Article (and letter) that an article's opening derogates, if any."""
    head = text[:400]
    m = DEROGATION.search(head)
    if not m:
        return None
    window = head[m.end() : m.end() + 260]
    art = DEROGATED_ART.search(window)
    if not art:
        return None
    letters = [
        (m["letter"] or m["more"]).lower()
        for m in DEROGATED_LETTER.finditer(window[:200])
    ]
    return {
        "article": art["art"],
        "letter": letters[0] if len(letters) == 1 else None,
        "letters": letters,
    }


GRANT_HEAD = re.compile(
    r"oggetto dell|cosa assicuriamo|chi e cosa assicuriamo|eventi assicurati|rischi assicurati|garanzie sempre operanti|le garanzie$",
    re.IGNORECASE,
)
CARVE_BACK = re.compile(
    r"fatto salvo|e fatto salvo|a meno che|salvo che|salvo quelli|tranne|ad eccezione|fatti salvi|purche|sono tuttavia compresi|restano compresi|copre|coprira"
)
EXCLUSION_HEAD = re.compile(
    r"esclusion|cosa non (?:è )?assicur|non assicuriamo|rischi esclusi", re.IGNORECASE
)
EXCLUSION_BODY = re.compile(
    r"^\s*(?:Sono (?:sempre |altresì |inoltre )?esclus|L'Impresa non (?:è obbligata|indennizza|risponde)|La Compagnia non (?:indennizza|risponde))",
    re.IGNORECASE,
)
FIGURE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s?%|\b(?:entro|dopo|oltre|per|dalle ore \d+ del)\s+(?:il\s+)?\d+°?\s*(?:giorni|giorno|ore|mesi|anni)\b"
    r"|\b\d+°?\s*(?:giorni|giorno|ore|mesi)\b|\b(?:euro|€)\s?\d[\d.,]*|\b\d[\d.,]*\s?(?:euro|€)",
    re.IGNORECASE,
)
SENTENCE = re.compile(r"[^.;\n]*(?:\.|;|\n|$)")
INLINE_HEAD = re.compile(
    r"(?:(?<=\n)|(?<=^)|(?<=\) ))(?:Art\.\s*(?P<art>\d+(?:\.\d+)*)\.?\s*[-–]\s*|(?P<lab>[A-Z]\d+(?:\.\d+)*)\)\s*[-–]?\s*)(?P<head>[^\n]{3,140})"
)
ACCENTS = str.maketrans("àáèéìíòóùú", "aaeeiioouu")


@lru_cache(maxsize=200_000)
def norm(text: str) -> str:
    """Lower-case, strip accents and the apostrophe-accent of capitalised words (ATTIVITA')."""
    t = (text or "").replace("\u2019", "'").lower().translate(ACCENTS)
    return re.sub(r"(?<=[aeiou])'(?=\W|$)", "", t)


STOP = {
    "il",
    "lo",
    "la",
    "i",
    "gli",
    "le",
    "di",
    "del",
    "della",
    "dei",
    "delle",
    "da",
    "dal",
    "in",
    "nel",
    "nella",
    "a",
    "al",
    "alla",
    "e",
    "o",
    "per",
    "con",
    "su",
    "che",
    "non",
    "si",
    "un",
    "una",
    "è",
}


@dataclass
class Unit:
    seg_id: str
    number: str | None
    heading: str
    path: str
    text: str
    chunks: list
    order: int
    section: str | None
    optional: str | None = None  # reason text when optional
    note: str | None = None  # one-article condition note
    tokens: Counter = field(default_factory=Counter)


def _strip(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _pieces(seg, heading: str):
    """Split a segment on inline article headings: [(number, heading, offset, text)]."""
    text = seg.text
    heads = [m for m in INLINE_HEAD.finditer(text) if m.start() > 0]
    first = (seg.number, heading, 0, text[: heads[0].start()] if heads else text)
    out = [first]
    for i, m in enumerate(heads):
        stop = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        label = m["art"] or m["lab"]
        head = _strip(m["head"])
        if len(head) > 70:
            head = head[:70].rsplit(" ", 1)[0] + "…"
        out.append(
            (
                label,
                (("Art. " + label + " - ") if m["art"] else (label + ") ")) + head,
                m.start(),
                text[m.start() : stop],
            )
        )
    return out


_UNITS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _units(doc) -> list[Unit]:
    """Cached per loaded document (a corpus is a read-only snapshot)."""
    if doc not in _UNITS:
        _UNITS[doc] = _build_units(doc)
    return _UNITS[doc]


ANCESTOR_NUMBER = re.compile(r"^(?:Art\.\s*)?(\d+(?:\.\d+)*)\b")


def _owner(path: str, units: list) -> "Unit | None":
    """The most recent unit whose number is the deepest numbered ancestor in ``path``."""
    for part in reversed(path.split(" > ")[:-1]):
        m = ANCESTOR_NUMBER.match(part.strip())
        if m:
            for u in reversed(units):
                if u.number == m.group(1):
                    return u
            return None
    return None


def _build_units(doc) -> list[Unit]:
    """Articles, clauses and inline-headed provisions in reading order, with activation context."""
    chunks_by_seg: dict[str, list] = {}
    for c in doc.chunks.values():
        chunks_by_seg.setdefault(c.logical_segment_id, []).append(c)
    units = []
    optional_reason = None
    pending_note = None
    order = 0
    root = None
    for seg in doc.segments.values():
        chunks = chunks_by_seg.get(seg.id, [])
        path = chunks[0].heading_path if chunks else ""
        new_root = path.split(" > ")[0] if path else root
        if seg.role == "part" or new_root != root:
            optional_reason, pending_note = (
                None,
                None,
            )  # a new section closes any open block
        root = new_root
        heading = path.split(" > ")[-1] if path else ""
        for number, head, offset, text in _pieces(seg, heading):
            order += 1
            if not number and chunks and text.strip() and offset == 0:
                # An unnumbered segment under a numbered article (e.g. split at a page break by a running
                # header) continues that article: merge it instead of losing it.
                owner = _owner(path, units)
                if owner is not None:
                    owner.text += "\n" + text
                    owner.chunks = owner.chunks + [
                        c for c in chunks if c not in owner.chunks
                    ]
            if number and chunks and text.strip():
                reason = None
                for ancestor in path.split(" > ")[:-1]:
                    if HEADING_OPTIONAL.search(ancestor):
                        reason = _strip(ancestor)
                        if "accessori" in ancestor.lower():
                            optional_reason = (
                                reason  # an accessory-section heading opens a block
                            )
                if reason is None and optional_reason:
                    reason = optional_reason
                head_open = OPEN_BLOCK.search(text[:250])
                if (
                    reason is None
                    and head_open
                    and not CLOSE_BLOCK.search(text[head_open.end() : 250])
                ):
                    reason = _strip(text[head_open.start() : head_open.start() + 160])
                sub_path = (
                    path
                    if offset == 0
                    else (
                        path.rsplit(" > ", 1)[0] + " > " + head
                        if " > " in path
                        else head
                    )
                )
                units.append(
                    Unit(
                        seg.id,
                        number,
                        head,
                        sub_path,
                        text,
                        chunks,
                        order,
                        (path.split(" > ")[0] if path else ""),
                        reason,
                        pending_note,
                    )
                )
            pending_note = None
            tail = text
            opens = list(OPEN_BLOCK.finditer(tail))
            closes = list(CLOSE_BLOCK.finditer(tail))
            last_open = opens[-1].start() if opens else -1
            last_close = closes[-1].start() if closes else -1
            if last_open > last_close:
                optional_reason = _strip(tail[last_open : last_open + 160])
            elif last_close > last_open:
                optional_reason = None
            note = NOTE_TAIL.search(text)
            if note and not OPEN_BLOCK.search(note.group(0)):
                pending_note = _strip(note.group(0))
    return units


def _terms(question: str) -> list[tuple[str, str, float, str]]:
    """(concept, Italian term, weight, kind) for the concepts a question names."""
    weight = {"peril": 3.0, "duty": 2.0, "term": 1.5, "qualifier": 1.0}
    return [
        (name, t, weight[kind], kind)
        for name, terms, kind in concepts(question)
        for t in terms
    ]


@lru_cache(maxsize=4096)
def _pattern(term: str) -> re.Pattern:
    t = norm(term)
    return re.compile(r"(?<!\w)" + re.escape(t) + (r"(?!\w)" if len(t) <= 6 else ""))


def _hits(term: str, text: str) -> int:
    return len(_pattern(term).findall(norm(text)))


def _quote(chunks, needle_start: int | None, text: str, start: int, end: int):
    """Map a span of the segment text to an exact chunk span."""
    snippet = text[start:end]
    for c in chunks:
        i = c.text.find(snippet)
        if i >= 0:
            return {
                "evidence_id": evidence_key(c.doc_id, c.chunk_id, i, i + len(snippet)),
                "doc_id": c.doc_id,
                "chunk_id": c.chunk_id,
                "heading_path": c.heading_path,
                "pages": list(c.pages),
                "quote": snippet,
                "start": i,
                "end": i + len(snippet),
            }
    return None


SENTENCE_END = re.compile(
    r"(?<!\bdef)(?<!\bart)(?<!\blett)(?<!\bpag)(?<!\bn)(?<!\d)\.(?=\s+[A-ZÀ-Ý(“\"]|\s*$)"
)


def _first_sentence(unit: Unit, limit: int = 420):
    text = unit.text
    m = re.search(r"\S", text)
    if not m:
        return None
    start = m.start()
    window = text[start : start + limit]
    stop = SENTENCE_END.search(window)
    end = start + (stop.end() if stop else len(window))
    while end > start and text[end - 1].isspace():
        end -= 1
    return _quote(unit.chunks, None, text, start, end)


BOUNDARY = re.compile(
    r"(?<!\d)\.|\.(?!\d)|[;\n]"
)  # a dot between digits (punto 2.9) is not a boundary


def _sentence_around(text: str, pos: int, limit: int = 260) -> tuple[int, int]:
    window = max(0, pos - limit - 1)
    before = [m.start() for m in BOUNDARY.finditer(text, window, pos)]
    start = (before[-1] + 1) if before else 0
    after = BOUNDARY.search(text, pos)
    end = after.start() + 1 if after else len(text)
    start = max(start, pos - limit)
    end = min(end, pos + limit)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


CONDITION = re.compile(
    r"a(?:lla)? condizione che|purch[ée]|solo se|soltanto se|in regola con|sono esclus|è esclus|restano esclus|non (?:sono|è) (?:indennizzabil|compres)"
    r"|perdita totale o parziale|perdita del diritto|decadenza|senza il (?:preventivo )?consenso|astenendosi|deve (?:comunicare|avvisare|dare)"
    r"|devono comunicare|ha (?:la )?facoltà di recedere|può recedere|potrà recedere|non risponde|limite di indennizzo|scoperto|franchigia",
    re.IGNORECASE,
)


STRONG_CUE = re.compile(
    r"a(?:lla)? condizione che|solo se|soltanto se|esclus|perdita|decadenza|in regola",
    re.IGNORECASE,
)


def _conditions(unit: Unit, skip: tuple[int, int] | None, terms=(), cap: int = 3):
    """Condition, exclusion, consequence or limit sentences, the most relevant to the question first.

    Relevance = question terms in the sentence (weighted) + a small bonus for strong cues; ties and
    zero-relevance sentences keep reading order. Output is in reading order.
    """
    found, seen = [], set()
    for m in CONDITION.finditer(unit.text):
        s, e = _sentence_around(unit.text, m.start(), limit=320)
        if (s, e) in seen or (skip and s < skip[1] and e > skip[0]):
            continue
        seen.add((s, e))
        q = _quote(unit.chunks, None, unit.text, s, e)
        if not q or len(q["quote"]) <= 25:
            continue
        if unit.text[s:e].rstrip().endswith(":"):
            q = (
                _with_list(unit, s, e) or q
            )  # a lead-in sentence is useless without its list
        sentence = q["quote"]
        rel = sum(w for _, t, w, _ in terms if _hits(t, sentence))
        rel += 0.5 if STRONG_CUE.search(sentence) else 0.0
        found.append((rel, s, {"cue": _strip(m.group(0)).lower(), "source": q}))
        if len(found) >= 40:
            break
    quotes = [item["source"]["quote"] for _, _, item in found]
    found = [  # drop a fragment already contained in a longer condition (e.g. a list lead-in plus its items)
        f
        for f in found
        if not any(
            f[2]["source"]["quote"] in q and f[2]["source"]["quote"] != q
            for q in quotes
        )
    ]
    best = sorted(found, key=lambda x: (-x[0], x[1]))[:cap]
    return [item for _, _, item in sorted(best, key=lambda x: x[1])]


def _with_list(unit: Unit, s: int, e: int, limit: int = 420) -> dict | None:
    """The lead-in sentence ``[s, e)`` (ending with ':') plus the start of the list it introduces.

    The list is cut after its last complete item (';' or '.') within ``limit`` characters; the result must
    still be one exact span of a single chunk, otherwise None.
    """
    tail = unit.text[e : e + limit]
    nxt = re.search(
        r"\n\s*\n(?!\s*(?:[a-z]\)|n\s|[-•–]|\d+[.)]))", tail
    )  # paragraph that is not a list item
    if nxt:
        tail = tail[: nxt.start()]
    cut = max(tail.rfind(";"), tail.rfind("."))
    if cut < 8:
        return None
    return _quote(unit.chunks, None, unit.text, s, e + cut + 1)


def _span_in(unit: Unit, q: dict | None) -> tuple[int, int] | None:
    if not q:
        return None
    i = unit.text.find(q["quote"])
    return (i, i + len(q["quote"])) if i >= 0 else None


def _figures(unit: Unit, cap: int = 4):
    out, seen = [], set()
    for m in FIGURE.finditer(unit.text):
        s, e = _sentence_around(unit.text, m.start())
        if (s, e) in seen:
            continue
        seen.add((s, e))
        q = _quote(unit.chunks, None, unit.text, s, e)
        if q:
            out.append({"figure": _strip(m.group(0)), "source": q})
        if len(out) >= cap:
            break
    return out


def _exclusion_lines(unit: Unit, terms, cap: int = 2):
    """For each peril concept, the exclusion line naming it most specifically."""
    letters = [
        (m.start("letter"), m["letter"]) for m in LETTER_MARK.finditer(unit.text)
    ]
    best: dict[str, tuple[int, int, int]] = {}
    for m in re.finditer(r"[^\n;]+", unit.text):
        line = m.group(0)
        letters_only = re.sub(r"[^A-Za-zÀ-ÿ]", "", line)
        if (
            letters_only
            and sum(ch.isupper() for ch in letters_only) > 0.7 * len(letters_only)
        ) or line.rstrip().endswith(":"):
            continue  # headings and list introductions, not exclusions
        for c, t, _, k in terms:
            if k != "peril" or not _hits(t, line):
                continue
            first = re.search(r"(?<!\w)" + re.escape(norm(t)), norm(line))
            if first and CARVE_BACK.search(
                norm(line)[: first.start()] or norm(line)[:20]
            ):
                continue  # the concept appears in an exception ("a meno che ... incendio")
            if c not in best or len(t) > best[c][0]:
                best[c] = (len(t), m.start(), m.end())
    spans: dict[tuple[int, int], list[str]] = {}
    for c, (_, s, e) in best.items():
        spans.setdefault((s, e), []).append(c)
    out = []
    for (s, e), named in sorted(spans.items())[:cap]:
        while s < e and unit.text[s].isspace():
            s += 1
        e = min(e + (1 if e < len(unit.text) and unit.text[e] == ";" else 0), s + 400)
        q = _quote(unit.chunks, None, unit.text, s, e)
        if q:
            letter = next((l for pos, l in reversed(letters) if pos <= s), None)
            out.append({"concepts": sorted(named), "letter": letter, "source": q})
    return out


COVERAGE_QUESTION = re.compile(
    r"\bcover(?:age|ed|s)?\b|\binsured\b|\bbasic\b|\bapproach\b|\ball risks\b|\bwhat is (?:covered|insured)",
    re.IGNORECASE,
)


def _score(units: list[Unit], terms, question: str = "") -> list[tuple[float, Unit]]:
    terms = [t for t in terms if t[3] != "qualifier"]
    kinds = {k for *_, k in terms}
    focus_kinds = (
        {"duty", "term"} & kinds
        if {"duty", "term"} & kinds and "peril" in kinds
        else kinds
    )
    focus = [t for t in terms if t[3] in focus_kinds]
    context = [t for t in terms if t[3] not in focus_kinds]
    n = len(units) or 1
    df = Counter()
    for u in units:
        df.update(
            {t for _, t, _, _ in terms if _hits(t, u.heading) or _hits(t, u.text)}
        )
    # Sections whose own heading names a focus concept: prefer provisions inside them.
    home = {
        c: {u.section for u in units if _hits(t, u.section)} for c, t, _, _ in focus
    }
    home = {c: secs for c, secs in home.items() if secs}
    scored = []
    for u in units:
        s = 0.0
        heading_concepts = set()
        root_only = True
        for concept, t, w, _ in focus:
            idf = math.log(1 + n / (1 + df[t]))
            h = min(_hits(t, u.heading), 1)
            r = 0 if h else min(_hits(t, u.section), 1)
            if h or r:
                heading_concepts.add(concept)
            if h:
                root_only = False
            s += w * idf * (4.0 * h + 2.0 * r + 0.4 * min(_hits(t, u.text), 3))
        if not heading_concepts:
            continue
        body_only = {
            c for c, t, _, _ in focus if c not in heading_concepts and _hits(t, u.text)
        }
        s *= 1 + 0.5 * (len(heading_concepts) - 1) + 0.25 * len(body_only)
        if any(c in home and u.section not in home[c] for c in heading_concepts):
            s *= 0.35
        if (
            root_only
            and len({c for c, *_ in focus}) == 1
            and GRANT_HEAD.search(u.heading.split(" - ")[-1])
        ):
            s *= 2.6 if COVERAGE_QUESTION.search(question) else 1.8
        if context:
            ctx = {
                c for c, t, _, _ in context if _hits(t, u.path) or _hits(t, u.section)
            }
            body = {c for c, t, _, _ in context if _hits(t, u.text)}
            s *= 1 + 1.5 * len(ctx) + 0.3 * len(body - ctx)
            if not ctx and not body:
                s *= 0.25
        scored.append((s, u))
    scored.sort(key=lambda x: (-x[0], x[1].order))
    return scored


def _heading_concepts(heading: str, terms) -> set[str]:
    return {c for c, t, _, _ in terms if _hits(t, heading)}


def find(
    corpus,
    doc_ids: list[str],
    question: str,
    per_doc: int = 3,
    candidates: dict | None = None,
) -> dict | None:
    """Governing provisions per document.

    ``candidates`` (optional) maps doc_id -> ordered list of ``Unit`` chosen by another ranker (the neural
    max-performance mode); the structural analysis below is the same either way.
    """
    terms = _terms(question)
    if not terms and not candidates:
        return None
    docs = []
    peril_focus = not ({"duty", "term"} & {t[3] for t in terms})
    for doc_id in doc_ids:
        doc = corpus.documents[doc_id]
        units = _units(doc)
        if candidates is not None and doc_id in candidates:
            chosen = list(candidates[doc_id])[:per_doc]
            selection = "neural"
        else:
            chosen = _rule_choice(units, terms, question, per_doc)
            selection = "rules"
        provisions = []
        numbers = {x.number for x in units}
        matched = [
            (
                u,
                "heading"
                if _heading_concepts(
                    u.heading, [t for t in terms if t[3] != "qualifier"]
                )
                else "section",
            )
            for u in chosen
        ]
        for u, how in matched:
            m = derogation(u.text)
            if m and m["article"] not in numbers and "." not in m["article"]:
                m = None
            local = LOCAL_OPTIONAL.search(u.text[:400])
            dependency = DEPENDENCY.search(u.text[:600])
            if EXCLUSION_HEAD.search(u.heading):
                activation = "exclusion"
            elif u.optional or local:
                activation = "optional"
            elif u.note or dependency:
                activation = "conditional"
            else:
                activation = "none_detected"
            provisions.append(
                {
                    "article": u.number,
                    "heading": u.heading,
                    "section": u.section or None,
                    "activation": activation,
                    "activation_basis": u.optional
                    or (_strip(local.group(0)) if local else None)
                    or u.note
                    or (
                        _strip(
                            u.text.__getitem__(
                                slice(*_sentence_around(u.text, dependency.start()))
                            )
                        )
                        if dependency
                        else None
                    ),
                    "derogates": m,
                    "concepts": sorted(_heading_concepts(u.heading, terms)),
                    "match": how,
                    "chunk_ids": [c.chunk_id for c in u.chunks],
                    "opening": (opening := _first_sentence(u)),
                    "figures": _figures(u),
                    "conditions": _conditions(u, _span_in(u, opening), terms),
                }
            )
        exclusions = []
        if peril_focus:
            # Exclusion lists naming a peril of the question: in the sections of the chosen
            # provisions, or anywhere when no heading matched.
            sections = {u.section for u in chosen}
            for u in units:
                if chosen and u.section not in sections:
                    continue
                if not (
                    EXCLUSION_HEAD.search(u.heading)
                    or EXCLUSION_BODY.search(u.text[:200])
                ):
                    continue
                for line in _exclusion_lines(u, terms):
                    back = [
                        p["article"]
                        for p in provisions
                        if p["derogates"]
                        and p["derogates"]["article"] == u.number
                        and (
                            not p["derogates"]["letters"]
                            or line["letter"] in p["derogates"]["letters"]
                        )
                        and set(p["concepts"]) & set(line["concepts"])
                    ]
                    exclusions.append(
                        {
                            "article": u.number,
                            "heading": u.heading,
                            **line,
                            "bought_back_by": back,
                        }
                    )
                if len(exclusions) >= 4:
                    break
        top = next(
            (p for p in provisions if p["match"] != "text"), None
        )  # status never from a text match
        if top is None:
            status = (
                "excluded_in_general_terms" if exclusions else "no_matching_provision"
            )
        elif top["activation"] == "exclusion":
            status = "excluded_in_general_terms"
        elif top["activation"] == "optional" and any(
            top["article"] in e["bought_back_by"] for e in exclusions
        ):
            status = "excluded_unless_optional_selected"
        elif top["activation"] == "optional":
            status = "optional_requires_schedule"
        elif top["activation"] == "conditional":
            status = "conditional_on_schedule"
        else:
            status = "provision_found"
        docs.append(
            {
                "doc_id": doc_id,
                "product": doc.product,
                "status": status,
                "provisions": provisions,
                "exclusions": exclusions,
                "selection": selection,
            }
        )
    if not any(d["provisions"] or d["exclusions"] for d in docs):
        return None
    for d in docs:
        d["summary"] = status_text(d)
    return {
        "concepts": sorted({c for c, *_ in terms}),
        "documents": docs,
        "ranker": (
            "lexical"
            if candidates is None
            else "neural"
            if all(d in candidates for d in doc_ids)
            else "hybrid"
        ),
    }


def _rule_choice(units, terms, question: str, per_doc: int) -> list:
    scored = _score(units, terms, question)
    best = scored[0][0] if scored else 0
    return [u for sc, u in scored if sc >= 0.45 * best][:per_doc]


def rules_confident(corpus, doc_id: str, question: str) -> bool:
    """True when the question names a glossary concept and the rules' top article has it in its heading.

    The hybrid mode keeps the rule-chosen articles for such documents and asks the neural ranker otherwise
    (topic outside the glossary, or only a section-level match).
    """
    terms = _terms(question)
    focus = [t for t in terms if t[3] != "qualifier"]
    if not focus:
        return False
    chosen = _rule_choice(_units(corpus.documents[doc_id]), terms, question, 1)
    return bool(chosen) and bool(_heading_concepts(chosen[0].heading, focus))


def status_text(d: dict) -> str:
    """One sentence about the cited articles only; never a finding of customer cover."""
    p = next((x for x in d["provisions"] if x.get("match") != "text"), None)
    excl = sorted({e["article"] for e in d["exclusions"]})
    art = f"art. {p['article']}" if p else ""
    return {
        "excluded_unless_optional_selected": f"Exclusion wording (art. {', '.join(excl)}) names this concept; optional {art}, which applies only if selected in the schedule, derogates it for its own scope.",
        "excluded_in_general_terms": (
            f"The best-matching article ({art}) is an exclusion."
            if p and p["activation"] == "exclusion"
            else f"Exclusion wording (art. {', '.join(excl)}) names this concept, and no article buying it back was found among articles whose headings match the question."
        ),
        "optional_requires_schedule": f"The best-matching article ({art}) is an optional guarantee: it applies only if selected in the schedule (selection unknown).",
        "conditional_on_schedule": f"The best-matching article ({art}) carries a condition note: {p['activation_basis'] if p else ''}",
        "provision_found": f"Best-matching article: {art}. No activation condition was detected in the document structure.",
        "no_matching_provision": "No article whose heading matches the question was found.",
    }[d["status"]]


def markdown(found: dict) -> str:
    lines = [
        "## Governing provisions for review",
        "",
        "Articles whose headings match the concepts in the question ("
        + ", ".join(found["concepts"])
        + "). Activation is read from the document structure; a general set cannot show the customer's selections. Review the full articles.",
        "",
    ]
    for d in found["documents"]:
        lines += [
            f"### {d['product']} ({d['doc_id']})",
            "",
            "**" + status_text(d) + "**",
            "",
        ]
        for p in d["provisions"]:
            act = {
                "optional": "optional: applies only if selected ("
                + (p["activation_basis"] or "")
                + ")",
                "conditional": "conditional: " + (p["activation_basis"] or ""),
                "none_detected": "no activation condition detected",
                "exclusion": "exclusion article",
            }[p["activation"]]
            der = (
                f"; derogates art. {p['derogates']['article']}"
                + (
                    f" letter {p['derogates']['letter']})"
                    if p["derogates"] and p["derogates"]["letter"]
                    else ""
                )
                if p["derogates"]
                else ""
            )
            lines.append(f"- **Art. {p['article']} · {p['heading']}** · {act}{der}")
            if p["opening"]:
                lines.append(
                    f"  - {_strip(p['opening']['quote'])} (`{p['opening']['evidence_id']}`, p. {', '.join(map(str, p['opening']['pages']))})"
                )
            for f in p["figures"]:
                lines.append(
                    f"  - {f['figure']}: {_strip(f['source']['quote'])} (`{f['source']['evidence_id']}`)"
                )
        for e in d["exclusions"]:
            back = (
                f" · bought back by art. {', '.join(e['bought_back_by'])} if selected"
                if e["bought_back_by"]
                else ""
            )
            lines.append(
                f"- Exclusion in art. {e['article']} ({', '.join(e['concepts'])}): {_strip(e['source']['quote'])} (`{e['source']['evidence_id']}`){back}"
            )
        lines.append("")
    return "\n".join(lines) + "\n"

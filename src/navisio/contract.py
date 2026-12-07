"""Document-local article lookup and bounded contract retrieval."""

import re
from collections import defaultdict
from dataclasses import replace

from . import deadlines, interruption, premium
from .models import Chunk, Document, Hit, Query
from .qualification import labels
from .retrieval import LexicalRetriever, Retriever, section_scopes, words
from .subclauses import SUFFIX, anchors, group_rule

NUMBER = r"\d+(?:\.\d+)*"
REFERENCE = re.compile(
    rf"\b(?:art(?:t?\.|icol[oi])|punt[oi]|clausol[ae]|article)\s*({NUMBER})",
    re.IGNORECASE,
)
HEADING_NUMBER = re.compile(
    rf"^(?:art(?:icolo|icle|\.)?\s*)?({NUMBER})(?=\s|$)", re.IGNORECASE
)
LIST_TAIL = re.compile(
    rf'\s*(?:[“"][^”"\n]{{1,100}}[”"]\s*)?(?:,|e|ed|and)\s+({NUMBER})\b', re.IGNORECASE
)
EXTERNAL = re.compile(r"\s*(?:del\s+codice|c\s*\.\s*c\.|del\s+d\.lgs)", re.IGNORECASE)


def root(chunk: Chunk) -> str:
    return chunk.heading_path.partition(">")[0].strip()


def normalized(text: str) -> str:
    return " ".join(words(text))


def references(text: str):
    for match in REFERENCE.finditer(text):
        if not EXTERNAL.match(text, match.end()):
            yield match[1]
            end = match.end()
            while tail := LIST_TAIL.match(text, end):
                yield tail[1]
                end = tail.end()


class Structure:
    def __init__(self, doc: Document):
        self.numbers = defaultdict(set)
        self.by_segment = defaultdict(list)
        self.article = {}
        self.roles = {}
        self.scopes = {}
        self.definitions = defaultdict(list)
        self.backrefs = defaultdict(list)
        for seg in doc.segments.values():
            if seg.number and re.fullmatch(NUMBER, seg.number):
                self.numbers[seg.number].add(seg.id)
        for chunk in doc.chunks.values():
            cid = chunk.chunk_id
            leaf = chunk.heading_path.rsplit(">", 1)[-1].strip()
            sid = chunk.logical_segment_id
            number = doc.segments[sid].number
            heading_number = HEADING_NUMBER.match(leaf)
            if not number and heading_number:
                number = heading_number[1]
                self.numbers[number].add(sid)
            self.roles[cid] = labels(leaf)
            if interruption.in_bi(root(chunk)):
                self.roles[cid] += tuple(interruption.retrieval_roles(chunk))
            if any(group_rule(chunk.text)):
                self.roles[cid] += ("optional_guarantee",)
            section = root(chunk)
            if section not in self.scopes:
                self.scopes[section] = section_scopes(section)
            # Include descendant chunks for structural articles with empty body.
            while sid is not None:
                seg = doc.segments[sid]
                self.by_segment[sid].append(cid)
                if not number and seg.number and seg.role != "part":
                    number = seg.number
                sid = seg.parent
            self.article[cid] = number
            if "definition" in labels(section) and ">" in chunk.heading_path:
                self.definitions[normalized(leaf)].append(cid)
            if "exception" in labels(chunk.text[:220]):
                for ref in references(chunk.text[:220]):
                    self.backrefs[ref].append(cid)
        for sid, ids in self.by_segment.items():
            ids.sort(
                key=lambda cid: (
                    doc.chunks[cid].logical_segment_id != sid,
                    doc.chunks[cid].heading_path.count(">"),
                    doc.chunks[cid].pages[0],
                    cid,
                )
            )

    def resolve(self, number: str):
        targets = self.numbers.get(number, ())
        if len(targets) != 1:
            return None, f"{'Ambiguous' if targets else 'Missing'} article {number}"
        candidates = self.by_segment[next(iter(targets))]
        if not candidates:
            return None, f"Article {number} has no indexed passage"
        cid = candidates[0]
        relation = f"explicit reference to article {number}"
        if self.article[cid] != number:
            relation += " (first indexed descendant)"
        return cid, relation

    def letter_targets(self, doc, text):
        for marker in REFERENCE.finditer(text):
            suffix = SUFFIX.match(text, marker.end())
            if not suffix:
                continue
            number, letter = marker[1], suffix[1].lower()
            owners = self.numbers.get(number, ())
            targets = []
            if len(owners) == 1:
                targets = [
                    cid
                    for cid in self.by_segment[next(iter(owners))]
                    if self.article[cid] == number
                    for _ in anchors(doc.chunks[cid].text, letter)
                ]
            yield number, letter, targets[0] if len(targets) == 1 else None

    def neighbors(self, doc: Document, chunk: Chunk):
        narrow = set()
        for number, letter, target in self.letter_targets(doc, chunk.text):
            narrow.add(number)
            reason = "explicit reference to" if target else "Unresolved reference to"
            yield target, f"{reason} article {number}({letter})"
        for number in dict.fromkeys(references(chunk.text)):
            if number not in narrow:
                yield self.resolve(number)
        for term in re.findall(r'[“"]([^"”\n]{2,65})[”"]', chunk.text):
            ids = self.definitions.get(normalized(term), [])
            if len({doc.chunks[c].logical_segment_id for c in ids}) == 1:
                yield ids[0], f"glossary entry for {term}"
            elif ids:
                yield None, f"Ambiguous glossary entry for {term}"
        number = self.article[chunk.chunk_id]
        if len(self.numbers.get(number, ())) == 1:
            for cid in self.backrefs.get(number, ()):
                if root(doc.chunks[cid]) == root(chunk):
                    for article, letter, target in self.letter_targets(
                        doc, doc.chunks[cid].text[:220]
                    ):
                        if article == number and target and target != chunk.chunk_id:
                            yield (
                                target,
                                f"target of cited derogation: article {number}({letter})",
                            )
                    yield cid, f"possible exception citing article {number}"


class ContractRetriever:
    def __init__(self, expansion_depth: int = 1, *, ranker: Retriever | None = None):
        if not 0 <= expansion_depth <= 8:
            raise ValueError("expansion-depth must be between 0 and 8")
        self.depth = expansion_depth
        self.lexical = ranker if ranker is not None else LexicalRetriever()
        self.indices = {}

    def query_notes(self, doc: Document, query: Query):
        if error := getattr(self.lexical, "error", ""):
            yield error
        for number in dict.fromkeys(references(query.question)):
            target, reason = self.indices[doc].resolve(number)
            if target is None:
                yield f"Requested provision unresolved: {reason}"

    def search(self, doc: Document, query: Query, k: int) -> list[Hit]:
        if doc not in self.indices:
            self.indices[doc] = Structure(doc)
        index = self.indices[doc]
        ranked = self.lexical.search(doc, query, len(doc.chunks))
        reasons = {
            h.chunk.chunk_id: h.reason for h in ranked if h.reason != "Lexical match"
        }
        scores = {hit.chunk.chunk_id: hit.score for hit in ranked}
        pool = [hit.chunk for hit in ranked]
        scoped = [c for c in pool if set(query.sections) & index.scopes[root(c)]]
        pool = scoped or pool
        chosen = {}
        depths = {}
        used = set()
        links = defaultdict(list)
        notes = defaultdict(list)

        def add(chunk, reason, depth=0):
            cid = chunk.chunk_id
            if cid not in chosen and len(chosen) < k:
                if cid in reasons:
                    reason += f" ({reasons[cid]})"
                chosen[cid] = Hit(chunk, scores.get(cid, 0.0), reason)
                used.add(chunk.logical_segment_id)
                depths[cid] = depth

        requested = tuple(references(query.question))
        for number in requested:
            cid, reason = index.resolve(number)
            if cid is not None:
                add(doc.chunks[cid], f"Requested provision: {reason}")
        if requested and not chosen:
            return []

        premium_tasks = premium.TASKS.intersection(query.investigations)
        if premium_tasks:
            for chunk, reason in premium.candidates(doc, index, premium_tasks, scores):
                add(chunk, reason)
                if len(chosen) >= k:
                    break
            # Keep expansions from the governing provisions within the normal budget.
            pool = []
        if "notification_requirement" in query.investigations:
            for scope in query.sections:
                for c in pool:
                    if scope in index.scopes[root(c)] and deadlines.NOTICE.search(
                        c.text
                    ):
                        add(c, "Primary notice in requested section")
                        break
            for c in doc.chunks.values():
                if deadlines.EXTENSION.search(c.heading_path.rsplit(">", 1)[-1]):
                    add(
                        c,
                        "Candidate extension; applicability requires an explicit target",
                    )
                    for parent in doc.chunks.values():
                        gate = deadlines.ACTIVATION.search(parent.text)
                        if (
                            gate
                            and root(parent) == root(c)
                            and (index.article[c.chunk_id] or "").startswith(
                                gate[1] + "."
                            )
                        ):
                            add(
                                parent,
                                "Activation wording for numbered extension group",
                            )
        # Search for governing headings within the requested subject. A reference
        # to coverage in a specialty clause body cannot promote it to a base clause.
        for task in query.investigations:
            # For broad coverage enquiries, pursue limits and exceptions through
            # the controlling passages. An arbitrary calculation example or
            # unrelated derogation in the same section is a poor starting point.
            if task == "limit" and "limit" not in query.topics:
                continue
            if task == "exception" and not {"exceptions", "exclusions"} & set(
                query.topics
            ):
                continue
            matches = [
                c
                for c in pool
                if task in index.roles[c.chunk_id]
                and (
                    c.logical_segment_id not in used
                    or (c.chunk_id not in chosen and any(group_rule(c.text)))
                )
            ]
            if matches:
                representative = min(
                    matches,
                    key=lambda c: (
                        doc.segments[c.logical_segment_id].role
                        not in {"article", "clause"},
                        task == "exclusion"
                        and "esclusion" not in c.heading_path.lower(),
                        c.heading_path.count(">"),
                        c.pages[0]
                        if task in {"coverage", "insured_events", "exclusion"}
                        else 0,
                        -scores[c.chunk_id],
                        c.chunk_id,
                    ),
                )
                if task in {
                    "coverage",
                    "insured_events",
                    "exclusion",
                    "optional_guarantee",
                    "notification_requirement",
                }:
                    sid = representative.logical_segment_id
                    representative = min(
                        (c for c in matches if c.logical_segment_id == sid),
                        key=lambda c: (c.pages[0], c.chunk_id),
                    )
                add(representative, f"Heading matches investigation: {task}", 0)
            if len(chosen) >= k:
                break
        if not chosen and pool:
            add(
                pool[0],
                "Highest fused match in selected scope"
                if reasons
                else "Highest lexical match in selected scope",
            )

        def expand():
            # Iterative breadth-first traversal; existing passages can be linked
            # repeatedly but are queued only once per search.
            queue = list(chosen)
            for cid in queue:
                if cid in visited:
                    continue
                visited.add(cid)
                if depths[cid] >= self.depth:
                    notes[cid].append(
                        "Expansion depth reached; onward references have not been checked."
                    )
                    continue
                for target, relation in index.neighbors(doc, doc.chunks[cid]):
                    if target is None:
                        notes[cid].append(relation)
                    elif target != cid:
                        if target not in chosen:
                            if len(chosen) >= k:
                                notes[cid].append(
                                    "Passage budget reached; additional related passages remain."
                                )
                                continue
                            add(doc.chunks[target], relation, depths[cid] + 1)
                            queue.append(target)
                        links[cid].append((target, relation))

        # Enumerated lists can continue across sibling chunks. Keep child
        # identifiers and count continuations against the ordinary budget.
        for cid in list(chosen):
            chunk = chosen[cid].chunk
            if "insured_events" in index.roles[cid] and re.match(
                r"^[a-z]\) ", chunk.text
            ):
                for sibling in index.by_segment[chunk.logical_segment_id]:
                    c = doc.chunks[sibling]
                    if (
                        c.logical_segment_id == chunk.logical_segment_id
                        and sibling != cid
                        and re.match(r"^[a-z]\) ", c.text)
                    ):
                        add(c, "Continuation of enumerated events")
                        if sibling in chosen:
                            links[cid].append((sibling, "same enumerated provision"))
                        else:
                            notes[cid].append(
                                "Passage budget omitted a list continuation."
                            )
        visited = set()
        expand()
        for chunk in pool:
            if len(chosen) >= k:
                break
            if chunk.logical_segment_id not in used:
                add(
                    chunk,
                    "Additional fused match in selected scope"
                    if reasons
                    else "Additional lexical match in selected scope",
                )
                expand()
        # Connect complementary headings as contextual candidates only.
        if chosen:
            anchor = next(iter(chosen))
            for cid, hit in chosen.items():
                if (
                    cid != anchor
                    and hit.reason.startswith("Heading matches")
                    and root(hit.chunk) == root(chosen[anchor].chunk)
                ):
                    links[anchor].append((cid, "same-section investigation"))
        return [
            replace(
                hit,
                article=index.article[cid],
                related=tuple(dict.fromkeys(links[cid])),
                reference_notes=tuple(dict.fromkeys(notes[cid])),
            )
            for cid, hit in chosen.items()
        ]

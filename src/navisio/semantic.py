"""Optional document-local vector search. No model discovery or downloads."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .models import Document, Hit, Query
from .retrieval import LexicalRetriever, section_scopes


class Embeddings(Protocol):
    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


class SemanticSearch(Protocol):
    def search(self, doc: Document, question: str, k: int) -> list[Hit]: ...


class Reranker(Protocol):
    def rerank(self, query: Query, candidates: list[Hit]) -> list[Hit]: ...


class LocalEncoder:
    """CPU Transformer encoder with masked mean pooling and bounded batches."""

    def __init__(self, path: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(
            pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>"
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(path / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        import numpy as np

        rows = []
        names = {i.name for i in self.session.get_inputs()}
        for start in range(0, len(texts), 8):
            batch = self.tokenizer.encode_batch(list(texts[start : start + 8]))
            ids = np.asarray([b.ids for b in batch], dtype=np.int64)
            mask = np.asarray([b.attention_mask for b in batch], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in names:
                inputs["token_type_ids"] = np.zeros_like(ids)
            tokens = self.session.run(None, inputs)[0]
            if tokens.ndim != 3 or tokens.shape[:2] != mask.shape:
                raise ValueError("Expected token-level encoder output")
            weights = mask[..., None].astype(tokens.dtype)
            rows.extend(((tokens * weights).sum(axis=1) / weights.sum(axis=1)).tolist())
        return rows


def unit(vector):
    values = tuple(map(float, vector))
    norm = math.hypot(*values)
    if not norm or not math.isfinite(norm):
        raise ValueError("Invalid embedding vector")
    return tuple(v / norm for v in values)


class VectorSearch:
    def __init__(self, backend: Embeddings):
        self.backend = backend
        self.indices = {}
        self.queries = {}

    def search(self, doc, question, k):
        if doc not in self.indices:
            chunks = list(doc.chunks.values())
            vectors = self.backend.encode(
                [c.heading_path + "\n" + c.text for c in chunks]
            )
            index = [(c, unit(v)) for c, v in zip(chunks, vectors, strict=True)]
            if len({len(v) for _, v in index}) != 1:
                raise ValueError("Inconsistent embedding dimensions")
            self.indices[doc] = index
        if question not in self.queries:
            (vector,) = self.backend.encode([question])
            self.queries[question] = unit(vector)
        ranked = [
            Hit(c, sum(x * y for x, y in zip(self.queries[question], v, strict=True)))
            for c, v in self.indices[doc]
        ]
        return sorted(ranked, key=lambda h: (-h.score, h.chunk.chunk_id))[:k]


@dataclass(frozen=True)
class Fusion:
    semantic_weight: float = 1.0
    rank_constant: int = 60
    semantic_candidates: int = 64

    def __post_init__(self):
        if (
            not math.isfinite(self.semantic_weight)
            or self.semantic_weight <= 0
            or min(self.rank_constant, self.semantic_candidates) < 1
        ):
            raise ValueError("Fusion weights and rank parameters must be positive")


class SegmentDiversity:
    def rerank(self, query, candidates):
        seen = set()
        first, repeats = [], []
        for hit in candidates:
            sid = hit.chunk.logical_segment_id
            (repeats if sid in seen else first).append(hit)
            seen.add(sid)
        return first + repeats


class HybridRanker:
    def __init__(
        self,
        semantic: SemanticSearch | None,
        fusion=Fusion(),
        reranker: Reranker | None = None,
        error="",
    ):
        self.lexical = LexicalRetriever()
        self.semantic = semantic
        self.fusion = fusion
        self.reranker = reranker
        self.error = error

    def search(self, doc, query, k):
        lexical = self.lexical.search(doc, query, k)
        if self.error or self.semantic is None:
            return lexical
        try:
            # Apply scope before the candidate cutoff, even for a narrow section.
            dense = self.semantic.search(doc, query.question, len(doc.chunks))
            eligible = []
            for hit in dense:
                if hit.chunk != doc.chunks.get(hit.chunk.chunk_id):
                    raise ValueError("Semantic candidate outside document snapshot")
                heading = hit.chunk.heading_path.partition(">")[0]
                if query.sections and not section_scopes(heading).intersection(
                    query.sections
                ):
                    continue
                if hit.score > 0:
                    eligible.append(hit)
                    if len(eligible) == self.fusion.semantic_candidates:
                        break
            scores, ranks = {}, {}
            for hits, weight, name in (
                (lexical, 1, "BM25"),
                (eligible, self.fusion.semantic_weight, "vector"),
            ):
                for rank, hit in enumerate(hits, 1):
                    cid = hit.chunk.chunk_id
                    scores[cid] = scores.get(cid, 0) + weight / (
                        self.fusion.rank_constant + rank
                    )
                    ranks.setdefault(cid, []).append(f"{name} rank {rank}")
            result = [
                Hit(doc.chunks[cid], scores[cid], ", ".join(ranks[cid]))
                for cid in sorted(scores, key=lambda cid: (-scores[cid], cid))
            ]
            if self.reranker:
                result = self.reranker.rerank(query, result)
            return result[:k]
        except Exception as exc:  # noqa: BLE001 - optional inference must not break retrieval
            self.error = f"Semantic retrieval unavailable ({type(exc).__name__}: {exc}); using contractual lexical retrieval."
            return lexical


def local_ranker(path, fusion, diversify):
    try:
        semantic = VectorSearch(LocalEncoder(path))
    except Exception as exc:  # noqa: BLE001 - optional binary runtime or weights may be unavailable
        return HybridRanker(
            None,
            error=f"Local encoder unavailable ({exc}); using contractual lexical retrieval.",
        )
    return HybridRanker(semantic, fusion, SegmentDiversity() if diversify else None)

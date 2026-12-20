"""Neural article ranking for the max-performance mode (GPU recommended, CPU works).

Pipeline per document:
1. dense: BGE-M3 (multilingual; English question vs Italian articles) cosine similarity over every article
   unit of the provision finder (``supplement.provisions._units``);
2. lexical: the glossary/heading ranking of the provision finder;
3. reciprocal-rank fusion of both lists;
4. cross-encoder rerank (bge-reranker-v2-m3) of the fused top candidates.

Models load lazily through ``sentence_transformers``; nothing is imported unless this mode is used.
Article embeddings are cached on disk per (model, document text) so repeated runs only embed questions.
"""

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..supplement import provisions

EMBED_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"


def unit_text(u, limit: int = 4000) -> str:
    return (u.path + "\n" + u.text)[:limit]


class STEmbedder:
    """sentence-transformers bi-encoder (normalised embeddings)."""

    def __init__(
        self, model: str = EMBED_MODEL, device: str | None = None, batch_size: int = 16
    ):
        from sentence_transformers import SentenceTransformer

        kwargs = {"device": device} if device else {}
        self.model_name = model
        self.model = SentenceTransformer(model, **kwargs)
        if device and device.startswith("cuda"):
            self.model.half()
        self.batch_size = batch_size

    def encode(self, texts: list[str]):
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )


class STReranker:
    """sentence-transformers cross-encoder; higher score = more relevant."""

    def __init__(
        self,
        model: str = RERANK_MODEL,
        device: str | None = None,
        max_length: int = 1024,
    ):
        from sentence_transformers import CrossEncoder

        kwargs = {"device": device} if device else {}
        self.model_name = model
        self.model = CrossEncoder(model, max_length=max_length, **kwargs)
        if device and device.startswith("cuda"):
            self.model.model.half()

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [
            float(x)
            for x in self.model.predict(
                [(query, t) for t in texts], batch_size=8, show_progress_bar=False
            )
        ]


@dataclass
class NeuralRanker:
    embedder: object
    reranker: object | None = None
    cache_dir: Path | None = None
    dense_k: int = 30
    lexical_k: int = 30
    rerank_k: int = 30
    rrf_k: int = 60
    _vectors: dict = field(default_factory=dict)
    timings: dict = field(default_factory=lambda: {"index_seconds": 0.0})

    def _index(self, doc):
        import numpy as np

        units = provisions._units(doc)
        texts = [unit_text(u) for u in units]
        key = hashlib.sha256(
            (
                getattr(self.embedder, "model_name", "embedder")
                + "\0"
                + "\0".join(texts)
            ).encode()
        ).hexdigest()[:24]
        if key in self._vectors:
            return units, self._vectors[key]
        path = self.cache_dir / f"{doc.doc_id}-{key}.npy" if self.cache_dir else None
        if path and path.exists():
            vectors = np.load(path)
        else:
            t = time.perf_counter()
            vectors = np.asarray(self.embedder.encode(texts), dtype="float32")
            self.timings["index_seconds"] += time.perf_counter() - t
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, vectors)
        self._vectors[key] = vectors
        return units, vectors

    def warm(self, corpus, doc_ids):
        for d in doc_ids:
            self._index(corpus.documents[d])

    def rank(
        self, corpus, doc_id: str, question: str, k: int = 4
    ) -> list[tuple[float, object, dict]]:
        """Top-k article units for one document: (score, unit, debug ranks)."""
        import numpy as np

        doc = corpus.documents[doc_id]
        units, vectors = self._index(doc)
        q = np.asarray(self.embedder.encode([question]), dtype="float32")[0]
        dense = np.argsort(-(vectors @ q))[: self.dense_k]
        dense_rank = {
            units[i].seg_id + "|" + str(units[i].number) + "|" + str(units[i].order): r
            for r, i in enumerate(dense)
        }
        terms = provisions._terms(question)
        lexical = (
            provisions._score(units, terms, question)[: self.lexical_k] if terms else []
        )
        key = lambda u: u.seg_id + "|" + str(u.number) + "|" + str(u.order)
        lexical_rank = {key(u): r for r, (_, u) in enumerate(lexical)}
        by_key = {key(u): u for u in units}
        fused = {}
        for ranks in (dense_rank, lexical_rank):
            for kk, r in ranks.items():
                fused[kk] = fused.get(kk, 0.0) + 1.0 / (self.rrf_k + r + 1)
        pool = sorted(fused, key=lambda kk: -fused[kk])[: self.rerank_k]
        if self.reranker is not None and pool:
            scores = self.reranker.score(
                question, [unit_text(by_key[kk], 2000) for kk in pool]
            )
            order = sorted(zip(scores, pool), key=lambda x: -x[0])
        else:
            order = [(fused[kk], kk) for kk in pool]
        return [
            (
                s,
                by_key[kk],
                {"dense": dense_rank.get(kk), "lexical": lexical_rank.get(kk)},
            )
            for s, kk in order[:k]
        ]

    def candidates(
        self, corpus, doc_ids: list[str], question: str, k: int = 3
    ) -> tuple[dict, dict]:
        out, debug = {}, {}
        for d in doc_ids:
            ranked = self.rank(corpus, d, question, k)
            out[d] = [u for _, u, _ in ranked]
            debug[d] = [
                {"article": u.number, "heading": u.heading, "score": round(s, 4), **r}
                for s, u, r in ranked
            ]
        return out, debug


def describe(ranker: NeuralRanker) -> str:
    return json.dumps(
        {
            "embedder": getattr(ranker.embedder, "model_name", None),
            "reranker": getattr(ranker.reranker, "model_name", None),
        }
    )

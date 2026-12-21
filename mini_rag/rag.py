"""Hybrid BM25 + cosine RAG with citations (stdlib only)."""
from __future__ import annotations

import math
import re

from .chunker import chunk_text, resolve_overlap
from .embed import HashingEmbedder, tokenize


class RagError(ValueError):
    pass


class MiniRAG:
    _BM25_K1 = 1.5
    _BM25_B = 0.75

    def __init__(self, dim=256, chunk_size=800, overlap=None, alpha=0.5):
        if not 0.0 <= alpha <= 1.0:
            raise RagError("alpha must be between 0 and 1")
        self.dim = dim
        self.chunk_size = chunk_size
        self.overlap = resolve_overlap(chunk_size, overlap)
        self.alpha = alpha
        self.embedder = HashingEmbedder(dim=dim)
        self.chunks = []  # dicts: doc_id, chunk, text, start, end, vector, tokens
        self._doc_ids = []

    # ------------------------------------------------------------ build
    def add_text(self, doc_id, text):
        if not isinstance(doc_id, str) or not doc_id:
            raise RagError("doc_id must be a non-empty string")
        if not isinstance(text, str):
            raise RagError("text must be a string")
        pieces = chunk_text(text, chunk_size=self.chunk_size, overlap=self.overlap)
        if not pieces:
            return 0
        added = 0
        for piece in pieces:
            tokens = tokenize(piece.text)
            self.chunks.append({
                "doc_id": doc_id,
                "chunk": piece.index,
                "text": piece.text,
                "start": piece.start,
                "end": piece.end,
                "tokens": tokens,
                "vector": self.embedder.embed(piece.text),
            })
            added += 1
        self._doc_ids.append(doc_id)
        return added

    def __len__(self):
        return len(self.chunks)

    def doc_ids(self):
        return list(self._doc_ids)

    # ------------------------------------------------------------ retrieve
    def _bm25_scores(self, query_tokens):
        n_docs = len(self.chunks)
        if n_docs == 0:
            return []
        avgdl = sum(len(c["tokens"]) for c in self.chunks) / n_docs
        df = {}
        for chunk in self.chunks:
            for term in set(chunk["tokens"]):
                df[term] = df.get(term, 0) + 1
        q_terms = list(dict.fromkeys(query_tokens))
        scores = []
        for chunk in self.chunks:
            tf = {}
            for tok in chunk["tokens"]:
                tf[tok] = tf.get(tok, 0) + 1
            dl = len(chunk["tokens"])
            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = math.log(1.0 + (n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5))
                denom = f + self._BM25_K1 * (1.0 - self._BM25_B + self._BM25_B * dl / (avgdl or 1.0))
                score += idf * (f * (self._BM25_K1 + 1.0)) / (denom or 1.0)
            scores.append(score)
        return scores

    @staticmethod
    def _minmax(values):
        if not values:
            return []
        lo, hi = min(values), max(values)
        if hi - lo <= 1e-12:
            # constant scores: all equal; normalise to 0.5 so blending stays sane
            return [0.5] * len(values)
        return [(v - lo) / (hi - lo) for v in values]

    def search(self, query, k=4, alpha=None):
        if not isinstance(query, str):
            raise RagError("query must be a string")
        if k <= 0:
            raise RagError("k must be positive")
        use_alpha = self.alpha if alpha is None else alpha
        if not 0.0 <= use_alpha <= 1.0:
            raise RagError("alpha must be between 0 and 1")
        if not self.chunks:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        query_vec = self.embedder.embed(query)
        cos = [HashingEmbedder.cosine(query_vec, chunk["vector"]) for chunk in self.chunks]
        bm25 = self._bm25_scores(query_tokens)
        cos_n = self._minmax(cos)
        bm25_n = self._minmax(bm25)
        rows = []
        for i, chunk in enumerate(self.chunks):
            score = use_alpha * cos_n[i] + (1.0 - use_alpha) * bm25_n[i]
            rows.append({
                "doc_id": chunk["doc_id"],
                "chunk": chunk["chunk"],
                "text": chunk["text"],
                "start": chunk["start"],
                "end": chunk["end"],
                "score": round(score, 6),
                "cosine": round(cos_n[i], 6),
                "bm25": round(bm25_n[i], 6),
            })
        rows.sort(key=lambda r: (-r["score"], r["doc_id"], r["chunk"]))
        return rows[:k]

    # ------------------------------------------------------------ answer
    def ask(self, question, k=4, llm=None):
        hits = self.search(question, k=k)
        citations = [
            {"n": i + 1, "doc_id": hit["doc_id"], "chunk": hit["chunk"],
             "score": hit["score"], "start": hit["start"], "end": hit["end"]}
            for i, hit in enumerate(hits)
        ]
        if not hits:
            return {"answer": "No relevant passages found in the index.", "citations": [],
                    "mode": "llm" if llm else "extractive"}
        if llm is not None:
            prompt = build_prompt(question, hits)
            try:
                answer = llm(prompt)
            except Exception as exc:  # surface a clear error to the caller
                raise RagError(f"LLM call failed: {exc}")
            if not isinstance(answer, str):
                raise RagError("LLM must return a string")
            return {"answer": answer, "citations": citations, "mode": "llm"}
        return {"answer": _extractive_answer(question, hits), "citations": citations,
                "mode": "extractive"}

    # ------------------------------------------------------------ persistence
    def to_dict(self):
        return {
            "version": 1,
            "config": {"dim": self.dim, "chunk_size": self.chunk_size,
                       "overlap": self.overlap, "alpha": self.alpha},
            "chunks": [
                {"doc_id": c["doc_id"], "chunk": c["chunk"], "text": c["text"],
                 "start": c["start"], "end": c["end"]}
                for c in self.chunks
            ],
        }

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or "chunks" not in data:
            raise RagError("invalid index data: missing 'chunks'")
        config = data.get("config", {})
        rag = cls(dim=config.get("dim", 256), chunk_size=config.get("chunk_size", 800),
                  overlap=config.get("overlap", 100), alpha=config.get("alpha", 0.5))
        for row in data["chunks"]:
            if not isinstance(row, dict) or "doc_id" not in row or "text" not in row:
                raise RagError("invalid chunk entry in index data")
            text = row["text"]
            if not isinstance(text, str):
                raise RagError("chunk text must be a string")
            rag.chunks.append({
                "doc_id": row["doc_id"],
                "chunk": row.get("chunk", 0),
                "text": text,
                "start": row.get("start", 0),
                "end": row.get("end", len(text)),
                "tokens": tokenize(text),
                "vector": rag.embedder.embed(text),
            })
            if row["doc_id"] not in rag._doc_ids:
                rag._doc_ids.append(row["doc_id"])
        return rag


def build_prompt(question, hits):
    """Grounding prompt with numbered passages."""
    lines = [
        "Answer the question using ONLY the passages below.",
        "Cite passages with their [n] markers. If the passages do not contain the answer, say so.",
        "",
    ]
    for i, hit in enumerate(hits, start=1):
        lines.append(f"[{i}] ({hit['doc_id']}): {hit['text'].strip()}")
    lines += ["", f"Question: {question.strip()}", "Answer:"]
    return "\n".join(lines)


def _query_terms(text):
    return set(tokenize(text))


def _extractive_answer(question, hits, max_sentences=2):
    q_terms = _query_terms(question)
    candidates = []
    for rank, hit in enumerate(hits):
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", hit["text"]) if s.strip()]
        for sent in sentences:
            terms = _query_terms(sent)
            overlap = len(q_terms & terms)
            if overlap == 0:
                continue
            # favour overlap, then earlier (higher-ranked) passages, then shorter sentences
            candidates.append((overlap, -rank, -len(sent), sent, rank + 1))
    if not candidates:
        top = hits[0]
        first_sentence = re.split(r"(?<=[.!?])\s+|\n+", top["text"].strip())[0]
        return f"{first_sentence} [1]"
    candidates.sort(key=lambda item: (-item[0], -item[1], -item[2]))
    picked = []
    seen = set()
    for overlap, neg_rank, neg_len, sent, rank in candidates:
        if sent in seen:
            continue
        seen.add(sent)
        picked.append(f"{sent} [{rank}]")
        if len(picked) >= max_sentences:
            break
    return " ".join(picked)

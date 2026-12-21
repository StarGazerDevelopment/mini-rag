"""Deterministic hashed bag-of-words embeddings (stdlib only)."""
from __future__ import annotations

import hashlib
import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lowercase alphanumeric tokenisation."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return _TOKEN_RE.findall(text.lower())


class HashingEmbedder:
    """MD5 feature hashing into signed buckets with sublinear TF, L2-normalised."""

    def __init__(self, dim=256):
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("dim must be a positive integer")
        self.dim = dim

    def embed(self, text):
        tokens = tokenize(text)
        counts = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        vec = [0.0] * self.dim
        for token, count in counts.items():
            digest = hashlib.md5(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:8], "little") % self.dim
            sign = 1.0 if digest[8] & 1 else -1.0
            vec[bucket] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec

    @staticmethod
    def cosine(a, b):
        if len(a) != len(b):
            raise ValueError("vectors must have the same dimension")
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

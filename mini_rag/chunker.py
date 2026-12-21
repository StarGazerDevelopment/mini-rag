"""Sentence-aware text chunking (stdlib only)."""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict

_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]*\s*")
_PARA_SPLIT_RE = re.compile(r"\n\s*\n")


@dataclass
class Chunk:
    index: int
    text: str
    start: int
    end: int

    def to_dict(self):
        return asdict(self)


def _units_with_spans(text):
    """Split text into (start, end) spans of paragraphs/sentences, in order."""
    units = []
    for para_match in re.finditer(r"[^\n](?:.|\n)*?(?=\n\s*\n|\Z)", text):
        para_start, para_end = para_match.span()
        para = text[para_start:para_end]
        if not para.strip():
            continue
        cursor = 0
        for sent in _SENTENCE_RE.finditer(para):
            s, e = sent.span()
            if para[s:e].strip():
                units.append((para_start + s + (len(para[s:e]) - len(para[s:e].lstrip())),
                              para_start + e))
            cursor = e
        if cursor < len(para) and para[cursor:].strip():
            units.append((para_start + cursor, para_start + len(para)))
    return units


def resolve_overlap(chunk_size, overlap):
    """Default overlap when None: min(100, chunk_size // 8); validate explicit values."""
    if overlap is None:
        return min(100, chunk_size // 8)
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    return overlap


def chunk_text(text, chunk_size=800, overlap=None):
    """Split text into chunks of at most chunk_size chars with overlap."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = resolve_overlap(chunk_size, overlap)
    if not text.strip():
        return []
    units = _units_with_spans(text)

    # Hard-split any unit longer than chunk_size into fixed windows.
    final_units = []
    for start, end in units:
        if end - start <= chunk_size:
            final_units.append((start, end))
        else:
            pos = start
            step = max(1, chunk_size - overlap)
            while pos < end:
                final_units.append((pos, min(end, pos + chunk_size)))
                if pos + chunk_size >= end:
                    break
                pos += step
    units = final_units
    if not units:
        return []

    chunks = []
    current = []  # indices into units

    def flush():
        if not current:
            return
        start = units[current[0]][0]
        end = units[current[-1]][1]
        chunks.append(Chunk(index=len(chunks), text=text[start:end], start=start, end=end))

    def overlap_units():
        """Trailing units of the just-flushed chunk totalling <= overlap chars."""
        if overlap <= 0 or not current:
            return []
        picked = []
        total = 0
        for idx in reversed(current):
            s, e = units[idx]
            if total + (e - s) > overlap:
                break
            picked.append(idx)
            total += e - s
        return list(reversed(picked))

    i = 0
    n = len(units)
    while i < n:
        start, end = units[i]
        if not current:
            current = [i]
            i += 1
            continue
        cur_start = units[current[0]][0]
        if end - cur_start <= chunk_size:
            current.append(i)
            i += 1
        else:
            flush()
            carry = overlap_units()
            current = list(carry)
            if i in current:
                i += 1
    flush()

    # Deduplicate identical spans produced by tiny hard-split carries and reindex.
    seen = set()
    result = []
    for chunk in chunks:
        key = (chunk.start, chunk.end)
        if key in seen:
            continue
        seen.add(key)
        result.append(Chunk(index=len(result), text=chunk.text, start=chunk.start, end=chunk.end))
    return result

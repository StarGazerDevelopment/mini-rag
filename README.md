# mini-rag

Zero-dependency **local retrieval-augmented generation pipeline** (Python 3.8+
stdlib only): sentence-aware chunking, deterministic hashed embeddings, hybrid
BM25 + cosine retrieval, and cited answers — extractive by default, or
generated with a local Ollama model.

No numpy, no LangChain, no vector service. Everything is a readable pure-Python
module you can audit and adapt.

## Usage

```bash
# Index a file or folder of .txt/.md files
python -m mini_rag index --docs ./notes --out index.json

# Retrieve top passages for a question
python -m mini_rag search --index index.json --query "how does RoPE work?" --k 3 --json

# Extractive cited answer (offline, deterministic)
python -m mini_rag ask --index index.json --query "how does RoPE work?"

# Generate an answer with a local Ollama model, grounded in the passages
python -m mini_rag ask --index index.json --query "how does RoPE work?" --llm llama3.2:1b
```

```python
from mini_rag import MiniRAG

rag = MiniRAG()
rag.add_text("paper", "Rotary position embeddings rotate query and key vectors ...")
rag.add_text("notes", "The launch code is ORANGE-42. Do not share it.")
hits = rag.search("launch code", k=2)
result = rag.ask("what is the launch code?")
print(result["answer"], result["citations"])
```

## How it works

1. **Chunking** (`chunker.py`) — text is split into paragraphs, then sentences,
   and packed greedily into chunks of at most `chunk_size` characters
   (default 800) with up to `overlap` characters (default `min(100,
   chunk_size // 8)`) of trailing units repeated. Chunks are exact slices of
   the original text.
2. **Hashed embedding** (`embed.py`) — lowercase alphanumeric tokens are hashed
   with MD5 into `dim` signed buckets (sublinear term frequency), then
   L2-normalised. Deterministic across processes and runs (unlike Python's
   `hash()`).
3. **Retrieval** (`rag.py`) — BM25 (k1=1.5, b=0.75) and cosine similarity are
   each min-max normalised over the candidate set and blended:
   `score = alpha * cosine + (1 - alpha) * bm25_norm` (default `alpha=0.5`).
4. **Answering** — `ask()` always retrieves top-k passages and numbers them
   `[1]..[k]`.
   - Without `llm`: **extractive** answer — the sentences in the top passages
     with the highest query-token overlap, each followed by its citation
     number.
   - With `llm` (a callable `prompt -> str`, or `--llm MODEL` via Ollama):
     a grounding prompt instructing the model to use only the passages and
     cite them; the return value includes the same citations.

## Honest scope

- Hashed embeddings are a **lexical** representation: they match words (and
  hashed collisions), not synonyms or paraphrase. This is real hybrid
  keyword+vector retrieval, not a semantic neural embedder. If you have an
  embedding model available, swapping in real vectors would improve semantic
  recall.
- Brute-force scan over all chunks per query: fine for hundreds to a few
  thousand chunks, not a large-scale engine.
- The extractive answer is a baseline: it quotes source sentences rather than
  synthesising. LLM quality depends on the model you point `--llm` at.
- `--llm` calls `http://127.0.0.1:11434` (Ollama) by default; nothing in the
  test suite requires Ollama or network access.
- Index JSON stores chunk text and metadata; vectors are recomputed on load
  (deterministic, and cheaper than storing float lists).

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover chunk coverage/bounds/overlap, embedder determinism/normalisation/
similarity ordering, BM25+cosine ranking on a corpus with a clear keyword
match, citation numbering, extractive answers containing the source sentence,
fake-LLM prompt contents and return shape, persistence round-trip, CLI
`index`/`search`/`ask` with JSON output, and error exit codes.

## License

MIT

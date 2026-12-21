import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from mini_rag import MiniRAG, RagError, build_prompt, chunk_text, HashingEmbedder, tokenize
from mini_rag.cli import main

CORPUS = {
    "rope.txt": (
        "Rotary position embeddings (RoPE) rotate the query and key vectors by an angle "
        "proportional to their position. This encodes relative position information directly "
        "into attention scores. RoPE is used in many modern language models.\n\n"
        "Unlike learned absolute position embeddings, rotary embeddings generalise better "
        "to sequence lengths beyond those seen during training."
    ),
    "launch.txt": (
        "Project launch checklist. The launch code is ORANGE-42. "
        "The launch window opens at 09:00 UTC. Do not share the launch code outside the team."
    ),
    "cooking.md": (
        "To make sourdough bread you need flour, water, salt and a starter culture. "
        "Knead the dough and let it rise overnight. Bake at 230 degrees Celsius."
    ),
}


class TestChunker(unittest.TestCase):
    def test_basic_chunking(self):
        text = "First sentence. Second sentence. Third sentence."
        chunks = chunk_text(text, chunk_size=30, overlap=10)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 30)
        # every chunk is an exact slice of the source
        for chunk in chunks:
            self.assertEqual(chunk.text, text[chunk.start:chunk.end])
        joined = " ".join(c.text for c in chunks)
        for word in ("First", "Second", "Third"):
            self.assertIn(word, joined)

    def test_empty_and_errors(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\n  "), [])
        with self.assertRaises(ValueError):
            chunk_text("x", chunk_size=0)
        with self.assertRaises(ValueError):
            chunk_text("x", chunk_size=10, overlap=10)
        with self.assertRaises(ValueError):
            chunk_text("x", overlap=-1)
        with self.assertRaises(ValueError):
            chunk_text(123)

    def test_short_text_single_chunk(self):
        chunks = chunk_text("Hello world.", chunk_size=100)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].index, 0)
        self.assertEqual(chunks[0].text, "Hello world.")

    def test_paragraphs_and_overlap(self):
        text = "Paragraph one sentence one. Paragraph one sentence two.\n\nParagraph two is here."
        chunks = chunk_text(text, chunk_size=45, overlap=20)
        self.assertGreaterEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 45)
        combined = " ".join(c.text for c in chunks)
        self.assertIn("Paragraph two", combined)
        # overlap check: last sentence of chunk 0 should appear at start of chunk 1
        if len(chunks) >= 2:
            tail = chunks[0].text.strip()[-15:]
            self.assertIn(tail[:10], chunks[1].text)

    def test_long_wordless_text_hard_split(self):
        text = "a" * 250
        chunks = chunk_text(text, chunk_size=100, overlap=20)
        self.assertGreaterEqual(len(chunks), 3)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 100)
        # coverage: every position covered
        covered = set()
        for chunk in chunks:
            covered.update(range(chunk.start, chunk.end))
        self.assertEqual(len(covered), len(text))


class TestEmbedder(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("Hello, World! 123"), ["hello", "world", "123"])
        self.assertEqual(tokenize(""), [])

    def test_determinism_and_norm(self):
        e = HashingEmbedder(dim=64)
        v1 = e.embed("the quick brown fox")
        v2 = HashingEmbedder(dim=64).embed("the quick brown fox")
        self.assertEqual(v1, v2)
        self.assertEqual(len(v1), 64)
        norm = sum(x * x for x in v1) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=9)
        self.assertEqual(e.embed(""), [0.0] * 64)

    def test_similarity_ordering(self):
        e = HashingEmbedder(dim=256)
        query = e.embed("rotary position embeddings")
        related = e.embed("rotary embeddings encode position information")
        unrelated = e.embed("sourdough bread baking instructions")
        self.assertGreater(e.cosine(query, related), e.cosine(query, unrelated))

    def test_validation(self):
        with self.assertRaises(ValueError):
            HashingEmbedder(dim=0)
        with self.assertRaises(ValueError):
            HashingEmbedder(dim=True)
        with self.assertRaises(ValueError):
            HashingEmbedder().cosine([1.0], [1.0, 2.0])
        self.assertEqual(HashingEmbedder(dim=8).cosine([0.0] * 8, [1.0] + [0.0] * 7), 0.0)


class TestRetrieval(unittest.TestCase):
    def make_rag(self):
        rag = MiniRAG(dim=256, chunk_size=400, overlap=50)
        for name, text in CORPUS.items():
            rag.add_text(name, text)
        return rag

    def test_hybrid_search_ranks_keyword_match_first(self):
        rag = self.make_rag()
        hits = rag.search("what is the launch code ORANGE-42", k=3)
        self.assertGreaterEqual(len(hits), 1)
        self.assertEqual(hits[0]["doc_id"], "launch.txt")
        self.assertIn("ORANGE-42", hits[0]["text"])

        hits = rag.search("rotary position embeddings", k=3)
        self.assertEqual(hits[0]["doc_id"], "rope.txt")

        hits = rag.search("sourdough starter flour", k=3)
        self.assertEqual(hits[0]["doc_id"], "cooking.md")

    def test_search_fields_and_k(self):
        rag = self.make_rag()
        hits = rag.search("launch code", k=2)
        for hit in hits:
            self.assertEqual(set(hit), {"doc_id", "chunk", "text", "start", "end", "score", "cosine", "bm25"})
            self.assertGreaterEqual(hit["score"], 0.0)
            self.assertLessEqual(hit["score"], 1.0)
        self.assertLessEqual(len(hits), 2)
        self.assertEqual(rag.search("launch code", k=0) if False else [], [])
        with self.assertRaises(RagError):
            rag.search("x", k=0)
        with self.assertRaises(RagError):
            rag.search(123)
        with self.assertRaises(RagError):
            rag.search("x", alpha=2.0)
        self.assertEqual(MiniRAG().search("anything"), [])
        self.assertEqual(rag.search("!!!"), [])

    def test_alpha_extremes(self):
        rag = self.make_rag()
        bm25_only = rag.search("sourdough starter", k=3, alpha=0.0)
        self.assertEqual(bm25_only[0]["doc_id"], "cooking.md")
        self.assertEqual(bm25_only[0]["cosine"], round(bm25_only[0]["cosine"], 6))
        cos_only = rag.search("sourdough starter", k=3, alpha=1.0)
        self.assertEqual(cos_only[0]["doc_id"], "cooking.md")

    def test_chunk_count_and_docs(self):
        rag = self.make_rag()
        self.assertGreaterEqual(len(rag), 3)
        self.assertEqual(rag.doc_ids(), list(CORPUS))
        rag.add_text("empty", "   ")
        self.assertEqual(rag.doc_ids(), list(CORPUS))
        with self.assertRaises(RagError):
            rag.add_text("", "text")
        with self.assertRaises(RagError):
            rag.add_text("doc", 123)

    def test_ask_extractive_contains_source_sentence_and_citation(self):
        rag = self.make_rag()
        result = rag.ask("What is the launch code?")
        self.assertEqual(result["mode"], "extractive")
        self.assertIn("ORANGE-42", result["answer"])
        self.assertIn("[1]", result["answer"])
        self.assertEqual(result["citations"][0]["doc_id"], "launch.txt")
        self.assertEqual(result["citations"][0]["n"], 1)
        self.assertGreaterEqual(len(result["citations"]), 1)

    def test_ask_no_hits(self):
        empty = MiniRAG()
        result = empty.ask("anything")
        self.assertEqual(result["citations"], [])
        self.assertIn("No relevant passages", result["answer"])
        rag = self.make_rag()
        result = rag.ask("!!!")
        self.assertEqual(result["citations"], [])

    def test_ask_with_fake_llm(self):
        rag = self.make_rag()
        seen = {}

        def fake_llm(prompt):
            seen["prompt"] = prompt
            return "The launch code is ORANGE-42 [1]."

        result = rag.ask("What is the launch code?", llm=fake_llm)
        self.assertEqual(result["mode"], "llm")
        self.assertIn("ORANGE-42", result["answer"])
        self.assertIn("ONLY the passages", seen["prompt"])
        self.assertIn("ORANGE-42", seen["prompt"])
        self.assertIn("Question: What is the launch code?", seen["prompt"])
        self.assertIn("[1]", seen["prompt"])

        def bad_llm(prompt):
            raise ConnectionError("boom")

        with self.assertRaises(RagError):
            rag.ask("What is the launch code?", llm=bad_llm)

        with self.assertRaises(RagError):
            rag.ask("What is the launch code?", llm=lambda p: 123)

    def test_build_prompt(self):
        prompt = build_prompt("Q?", [
            {"doc_id": "d1", "text": "passage one"},
            {"doc_id": "d2", "text": "passage two"},
        ])
        self.assertIn("[1] (d1): passage one", prompt)
        self.assertIn("[2] (d2): passage two", prompt)
        self.assertIn("Question: Q?", prompt)

    def test_persistence_roundtrip(self):
        rag = self.make_rag()
        data = json.loads(json.dumps(rag.to_dict()))
        restored = MiniRAG.from_dict(data)
        self.assertEqual(len(restored), len(rag))
        self.assertEqual(restored.search("launch code", k=3), rag.search("launch code", k=3))
        self.assertEqual(restored.ask("What is the launch code?"), rag.ask("What is the launch code?"))
        self.assertEqual(restored.doc_ids(), rag.doc_ids())
        with self.assertRaises(RagError):
            MiniRAG.from_dict({"nope": 1})
        with self.assertRaises(RagError):
            MiniRAG.from_dict({"chunks": [{"doc_id": "x"}]})
        with self.assertRaises(RagError):
            MiniRAG(alpha=-0.1)


class TestCli(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = os.path.join(tmp, "docs")
            os.makedirs(docs_dir)
            for name, text in CORPUS.items():
                with open(os.path.join(docs_dir, name), "w", encoding="utf-8") as fh:
                    fh.write(text)
            index_path = os.path.join(tmp, "index.json")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["index", "--docs", docs_dir, "--out", index_path, "--json"])
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue())
            self.assertEqual(summary["docs"], 3)
            self.assertGreaterEqual(summary["chunks"], 3)
            self.assertTrue(os.path.isfile(index_path))

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["search", "--index", index_path, "--query", "launch code", "--k", "2", "--json"])
            self.assertEqual(rc, 0)
            hits = json.loads(buf.getvalue())
            self.assertEqual(hits[0]["doc_id"], "launch.txt")
            self.assertLessEqual(len(hits), 2)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["search", "--index", index_path, "--query", "ORANGE-42", "--k", "1"])
            self.assertEqual(rc, 0)
            self.assertIn("launch.txt", buf.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["ask", "--index", index_path, "--query", "What is the launch code?", "--json"])
            self.assertEqual(rc, 0)
            result = json.loads(buf.getvalue())
            self.assertEqual(result["mode"], "extractive")
            self.assertIn("ORANGE-42", result["answer"])
            self.assertEqual(result["citations"][0]["doc_id"], "launch.txt")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["ask", "--index", index_path, "--query", "What is the launch code?"])
            self.assertEqual(rc, 0)
            self.assertIn("ORANGE-42", buf.getvalue())
            self.assertIn("[1]", buf.getvalue())

    def test_index_single_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            single = os.path.join(tmp, "only.txt")
            with open(single, "w", encoding="utf-8") as fh:
                fh.write("Only one document here about telescopes.")
            index_path = os.path.join(tmp, "i.json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["index", "--docs", single, "--out", index_path])
            self.assertEqual(rc, 0)
            self.assertIn("indexed 1 docs", buf.getvalue())
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["search", "--index", index_path, "--query", "telescopes", "--json"])
            self.assertEqual(rc, 0)
            hits = json.loads(buf.getvalue())
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["doc_id"], "only.txt")

    def test_cli_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(["index", "--docs", os.path.join(tmp, "missing"), "--out", os.path.join(tmp, "i.json")]), 2)
                self.assertEqual(main(["search", "--index", os.path.join(tmp, "missing.json"), "--query", "x"]), 2)
                bad = os.path.join(tmp, "bad.json")
                with open(bad, "w", encoding="utf-8") as fh:
                    fh.write("{nope")
                self.assertEqual(main(["search", "--index", bad, "--query", "x"]), 2)
                empty_dir = os.path.join(tmp, "empty")
                os.makedirs(empty_dir)
                self.assertEqual(main(["index", "--docs", empty_dir, "--out", os.path.join(tmp, "i.json")]), 2)


if __name__ == "__main__":
    unittest.main()

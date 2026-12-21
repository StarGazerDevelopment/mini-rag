"""CLI for mini-rag (stdlib only)."""
from __future__ import annotations

import argparse
import json
import os
import sys

from mini_rag.rag import MiniRAG, RagError

TEXT_EXTS = {".txt", ".md", ".markdown", ".rst", ".text"}


def _collect_docs(path):
    """Return list of (doc_id, text) from a file or directory of text files."""
    if not os.path.exists(path):
        raise RagError(f"path not found: {path}")
    files = []
    if os.path.isfile(path):
        files.append(path)
    else:
        for root, dirs, names in os.walk(path):
            dirs.sort()
            for name in sorted(names):
                if os.path.splitext(name)[1].lower() in TEXT_EXTS:
                    files.append(os.path.join(root, name))
    docs = []
    for full in files:
        try:
            with open(full, "r", encoding="utf-8-sig", errors="replace") as fh:
                text = fh.read()
        except OSError as exc:
            raise RagError(f"cannot read {full}: {exc}")
        if not text.strip():
            continue
        rel = os.path.relpath(full, path if os.path.isdir(path) else os.path.dirname(path) or ".")
        docs.append((rel.replace(os.sep, "/"), text))
    if not docs:
        raise RagError(f"no readable text files found at {path}")
    return docs


def build_parser():
    parser = argparse.ArgumentParser(prog="mini-rag", description="Zero-dependency local RAG: chunk, hybrid retrieve, cite.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("index")
    p.add_argument("--docs", required=True, help="File or directory of .txt/.md files")
    p.add_argument("--out", required=True)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--chunk-size", type=int, default=800)
    p.add_argument("--overlap", type=int, default=None, help="Default: min(100, chunk_size // 8)")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("search")
    p.add_argument("--index", required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("ask")
    p.add_argument("--index", required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--llm", default=None, help="Ollama model name (omit for extractive answer)")
    p.add_argument("--host", default="http://127.0.0.1:11434")
    p.add_argument("--json", action="store_true")
    return parser


def _load_index(path):
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
    except OSError as exc:
        raise RagError(f"cannot read index {path}: {exc}")
    except json.JSONDecodeError as exc:
        raise RagError(f"invalid index JSON: {exc.msg}")
    return MiniRAG.from_dict(data)


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "index":
            docs = _collect_docs(args.docs)
            rag = MiniRAG(dim=args.dim, chunk_size=args.chunk_size, overlap=args.overlap, alpha=args.alpha)
            for doc_id, text in docs:
                rag.add_text(doc_id, text)
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(rag.to_dict(), fh, ensure_ascii=False)
            summary = {"index": args.out, "docs": len(docs), "chunks": len(rag)}
            if args.json:
                print(json.dumps(summary, indent=2))
            else:
                print(f"indexed {len(docs)} docs into {len(rag)} chunks -> {args.out}")
            return 0
        if args.command == "search":
            rag = _load_index(args.index)
            hits = rag.search(args.query, k=args.k, alpha=args.alpha)
            if args.json:
                print(json.dumps(hits, ensure_ascii=False, indent=2))
            else:
                for i, hit in enumerate(hits, start=1):
                    snippet = " ".join(hit["text"].split())[:120]
                    print(f"[{i}] score={hit['score']:.4f} ({hit['doc_id']}#{hit['chunk']}) {snippet}")
            return 0
        if args.command == "ask":
            rag = _load_index(args.index)
            llm = None
            if args.llm:
                from mini_rag.ollama_llm import make_ollama_llm

                llm = make_ollama_llm(args.llm, host=args.host)
            result = rag.ask(args.query, k=args.k, llm=llm)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(result["answer"])
                print()
                for cit in result["citations"]:
                    print(f"[{cit['n']}] {cit['doc_id']}#{cit['chunk']} (score {cit['score']:.4f})")
            return 0
    except RagError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())

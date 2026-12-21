"""Zero-dependency local RAG: chunking, hashed embeddings, hybrid retrieval, cited answers."""
from .chunker import Chunk, chunk_text  # noqa: F401
from .embed import HashingEmbedder, tokenize  # noqa: F401
from .rag import MiniRAG, RagError, build_prompt  # noqa: F401

__version__ = "1.0.0"

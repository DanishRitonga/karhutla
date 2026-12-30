"""Simple Retrieval-Augmented Generation (RAG) package."""

from .embeddings import LocalEmbedder
from .gemini_client import GeminiClient
from .rag_engine import answer_question, build_index, retrieve_relevant_chunks

__all__ = [
    "LocalEmbedder",
    "GeminiClient",
    "build_index",
    "retrieve_relevant_chunks",
    "answer_question",
]

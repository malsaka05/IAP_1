"""
Embedding module for Forensic Psychiatry RAG System
Handles text embeddings for Brazilian Portuguese medical/legal documents
"""

from .embedding_generator import EmbeddingGenerator
from .embedding_config import EmbeddingConfig

__all__ = ["EmbeddingGenerator", "EmbeddingConfig"] 
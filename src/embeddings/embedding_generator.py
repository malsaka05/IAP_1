"""
Embedding generator for Forensic Psychiatry RAG System
Handles text embeddings using BioBERT and Sentence Transformers
Optimized for Brazilian Portuguese medical/legal documents
"""

import numpy as np
import torch
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path
from loguru import logger
import hashlib
import pickle
from datetime import datetime

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    logger.warning("sentence-transformers not installed. Install with: pip install sentence-transformers")
    SentenceTransformer = None

try:
    from transformers import AutoTokenizer, AutoModel
except ImportError:
    logger.warning("transformers not installed. Install with: pip install transformers")
    AutoTokenizer = AutoModel = None

from .embedding_config import EmbeddingConfig
from ..utils.models import Document, TextChunk


class EmbeddingGenerator:
    """Generate embeddings for Portuguese medical/legal text"""
    
    def __init__(self, config: Optional[EmbeddingConfig] = None):
        self.config = config or EmbeddingConfig()
        
        # Initialize models
        self.sentence_transformer = None
        self.biobert_tokenizer = None
        self.biobert_model = None
        
        # Cache settings
        self.cache_dir = self.config.get_cache_dir() / "embeddings"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.enable_cache = True
        
        # Load models
        self._load_models()
        
        logger.info("EmbeddingGenerator initialized successfully")
    
    def _load_models(self):
        """Load embedding models"""
        try:
            # Load Sentence Transformer
            if SentenceTransformer:
                st_config = self.config.get_sentence_transformer_config()
                logger.info(f"Loading Sentence Transformer: {st_config['model_name']}")
                self.sentence_transformer = SentenceTransformer(
                    st_config['model_name'],
                    device=st_config['device'],
                    cache_folder=str(self.cache_dir / "sentence_transformers")
                )
                logger.info("Sentence Transformer loaded successfully")
            
            # Load BioBERT
            if AutoTokenizer and AutoModel:
                biobert_config = self.config.get_biobert_config()
                logger.info(f"Loading BioBERT: {biobert_config['model_name']}")
                
                self.biobert_tokenizer = AutoTokenizer.from_pretrained(
                    biobert_config['model_name'],
                    cache_dir=str(self.cache_dir / "biobert")
                )
                self.biobert_model = AutoModel.from_pretrained(
                    biobert_config['model_name'],
                    cache_dir=str(self.cache_dir / "biobert")
                )
                self.biobert_model.to(biobert_config['device'])
                self.biobert_model.eval()
                logger.info("BioBERT loaded successfully")
                
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise
    
    def _get_cache_key(self, text: str, model_type: str) -> str:
        """Generate cache key for text and model combination"""
        content = f"{text}_{model_type}_{self.config.device}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _load_from_cache(self, cache_key: str) -> Optional[np.ndarray]:
        """Load embedding from cache"""
        if not self.enable_cache:
            return None
        
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    return pickle.load(f)
            except Exception as e:
                logger.warning(f"Failed to load from cache: {e}")
        return None
    
    def _save_to_cache(self, cache_key: str, embedding: np.ndarray):
        """Save embedding to cache"""
        if not self.enable_cache:
            return
        
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(embedding, f)
        except Exception as e:
            logger.warning(f"Failed to save to cache: {e}")
    
    def generate_sentence_transformer_embedding(self, text: str) -> np.ndarray:
        """Generate embedding using Sentence Transformer"""
        if not self.sentence_transformer:
            raise RuntimeError("Sentence Transformer not loaded")
        
        # Check cache first
        cache_key = self._get_cache_key(text, "sentence_transformer")
        cached_embedding = self._load_from_cache(cache_key)
        if cached_embedding is not None:
            return cached_embedding
        
        try:
            # Generate embedding
            embedding = self.sentence_transformer.encode(
                text,
                convert_to_numpy=True,
                normalize_embeddings=True
            )
            
            # Save to cache
            self._save_to_cache(cache_key, embedding)
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating sentence transformer embedding: {e}")
            raise
    
    def generate_biobert_embedding(self, text: str) -> np.ndarray:
        """Generate embedding using BioBERT"""
        if not self.biobert_model or not self.biobert_tokenizer:
            raise RuntimeError("BioBERT not loaded")
        
        # Check cache first
        cache_key = self._get_cache_key(text, "biobert")
        cached_embedding = self._load_from_cache(cache_key)
        if cached_embedding is not None:
            return cached_embedding
        
        try:
            # Tokenize text
            biobert_config = self.config.get_biobert_config()
            inputs = self.biobert_tokenizer(
                text,
                return_tensors="pt",
                max_length=biobert_config['max_length'],
                truncation=True,
                padding=True
            )
            
            # Move to device
            inputs = {k: v.to(biobert_config['device']) for k, v in inputs.items()}
            
            # Generate embedding
            with torch.no_grad():
                outputs = self.biobert_model(**inputs)
                # Use [CLS] token embedding
                embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            
            # Normalize embedding
            embedding = embedding / np.linalg.norm(embedding, axis=1, keepdims=True)
            embedding = embedding.squeeze()
            
            # Save to cache
            self._save_to_cache(cache_key, embedding)
            
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating BioBERT embedding: {e}")
            raise
    
    def generate_embedding(self, text: str, model_type: str = "sentence_transformer") -> np.ndarray:
        """Generate embedding using specified model type"""
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        text = text.strip()
        
        if model_type == "sentence_transformer":
            return self.generate_sentence_transformer_embedding(text)
        elif model_type == "biobert":
            return self.generate_biobert_embedding(text)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def generate_batch_embeddings(self, texts: List[str], model_type: str = "sentence_transformer") -> List[np.ndarray]:
        """Generate embeddings for a batch of texts with true GPU batch processing"""
        if not texts:
            return []
        
        if model_type == "sentence_transformer":
            return self._generate_sentence_transformer_batch(texts)
        elif model_type == "biobert":
            return self._generate_biobert_batch(texts)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def _generate_sentence_transformer_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Generate embeddings using Sentence Transformer with true batch processing"""
        if not self.sentence_transformer:
            raise RuntimeError("Sentence Transformer not loaded")
        
        try:
            # Use Sentence Transformer's native batch processing for maximum GPU utilization
            embeddings = self.sentence_transformer.encode(
                texts,
                batch_size=self.config.get_sentence_transformer_config()['batch_size'],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=len(texts) > 10,  # Show progress for large batches
                device=self.config.device
            )
            
            logger.info(f"🚀 Generated {len(embeddings)} GPU embeddings in batch "
                       f"(batch_size={self.config.get_sentence_transformer_config()['batch_size']})")
            
            # Convert to list of arrays
            return [emb for emb in embeddings]
            
        except Exception as e:
            logger.error(f"Batch embedding failed, falling back to individual processing: {e}")
            # Fallback to individual processing
            return self._generate_individual_embeddings(texts, "sentence_transformer")
    
    def _generate_biobert_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Generate embeddings using BioBERT with batch processing"""
        if not self.biobert_model or not self.biobert_tokenizer:
            raise RuntimeError("BioBERT not loaded")
        
        try:
            biobert_config = self.config.get_biobert_config()
            batch_size = biobert_config['batch_size']
            embeddings = []
            
            # Process in smaller batches for BioBERT
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                
                # Tokenize batch
                inputs = self.biobert_tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    max_length=biobert_config['max_length'],
                    truncation=True,
                    padding=True
                )
                
                # Move to device
                inputs = {k: v.to(biobert_config['device']) for k, v in inputs.items()}
                
                # Generate embeddings
                with torch.no_grad():
                    outputs = self.biobert_model(**inputs)
                    # Use [CLS] token embeddings
                    batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                
                # Normalize embeddings
                batch_embeddings = batch_embeddings / np.linalg.norm(batch_embeddings, axis=1, keepdims=True)
                
                embeddings.extend([emb for emb in batch_embeddings])
                
                logger.debug(f"Processed BioBERT batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")
            
            logger.info(f"🚀 Generated {len(embeddings)} BioBERT GPU embeddings in batches")
            return embeddings
            
        except Exception as e:
            logger.error(f"BioBERT batch embedding failed: {e}")
            # Fallback to individual processing
            return self._generate_individual_embeddings(texts, "biobert")
    
    def _generate_individual_embeddings(self, texts: List[str], model_type: str) -> List[np.ndarray]:
        """Fallback method for individual embedding generation"""
        embeddings = []
        for text in texts:
            try:
                embedding = self.generate_embedding(text, model_type)
                embeddings.append(embedding)
            except Exception as e:
                logger.error(f"Error processing text individually: {e}")
                # Add zero embedding for failed texts
                dim = self.config.get_embedding_dimension(model_type)
                embeddings.append(np.zeros(dim))
        
        logger.warning(f"Generated {len(embeddings)} embeddings individually (fallback mode)")
        return embeddings
    
    def embed_document(self, document: Document, model_type: str = "sentence_transformer") -> Dict[str, Any]:
        """Generate embedding for a document"""
        try:
            embedding = self.generate_embedding(document.content, model_type)
            
            return {
                'document_id': document.id,
                'embedding': embedding,
                'model_type': model_type,
                'content_length': len(document.content),
                'document_type': document.document_type,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error embedding document {document.id}: {e}")
            raise
    
    def embed_chunks(self, chunks: List[TextChunk], model_type: str = "sentence_transformer") -> List[Dict[str, Any]]:
        """Generate embeddings for text chunks"""
        chunk_embeddings = []
        
        # Extract texts
        texts = [chunk.content for chunk in chunks]
        
        # Generate embeddings in batch
        embeddings = self.generate_batch_embeddings(texts, model_type)
        
        # Create chunk embedding records
        for chunk, embedding in zip(chunks, embeddings):
            chunk_embeddings.append({
                'chunk_id': chunk.id,
                'document_id': chunk.document_id,
                'embedding': embedding,
                'model_type': model_type,
                'content_length': len(chunk.content),
                'chunk_index': chunk.chunk_index,
                'start_char': chunk.start_char,
                'end_char': chunk.end_char,
                'timestamp': datetime.now().isoformat()
            })
        
        logger.info(f"Generated embeddings for {len(chunk_embeddings)} chunks")
        return chunk_embeddings
    
    def embed_documents_batch(self, documents: List[Document], model_type: str = "sentence_transformer") -> List[Dict[str, Any]]:
        """Generate embeddings for multiple documents"""
        document_embeddings = []
        
        # Extract texts
        texts = [doc.content for doc in documents]
        
        # Generate embeddings in batch
        embeddings = self.generate_batch_embeddings(texts, model_type)
        
        # Create document embedding records
        for document, embedding in zip(documents, embeddings):
            document_embeddings.append({
                'document_id': document.id,
                'embedding': embedding,
                'model_type': model_type,
                'content_length': len(document.content),
                'document_type': document.document_type,
                'source': document.source,
                'timestamp': datetime.now().isoformat()
            })
        
        logger.info(f"Generated embeddings for {len(document_embeddings)} documents")
        return document_embeddings
    
    def get_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between two embeddings"""
        # Ensure embeddings are normalized
        embedding1 = embedding1 / np.linalg.norm(embedding1)
        embedding2 = embedding2 / np.linalg.norm(embedding2)
        
        return float(np.dot(embedding1, embedding2))
    
    def find_similar_chunks(self, query_embedding: np.ndarray, chunk_embeddings: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """Find most similar chunks to a query embedding"""
        similarities = []
        
        for chunk_data in chunk_embeddings:
            similarity = self.get_similarity(query_embedding, chunk_data['embedding'])
            similarities.append({
                'chunk_id': chunk_data['chunk_id'],
                'document_id': chunk_data['document_id'],
                'similarity': similarity,
                'chunk_data': chunk_data
            })
        
        # Sort by similarity and return top k
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        return similarities[:top_k]
    
    def get_embedding_stats(self) -> Dict[str, Any]:
        """Get statistics about embedding generation"""
        cache_files = list(self.cache_dir.glob("*.pkl"))
        
        return {
            'cache_size': len(cache_files),
            'cache_directory': str(self.cache_dir),
            'sentence_transformer_loaded': self.sentence_transformer is not None,
            'biobert_loaded': self.biobert_model is not None,
            'device': self.config.device,
            'embedding_dimensions': {
                'sentence_transformer': self.config.get_embedding_dimension('sentence_transformer'),
                'biobert': self.config.get_embedding_dimension('biobert')
            }
        }
    
    def clear_cache(self):
        """Clear embedding cache"""
        try:
            cache_files = list(self.cache_dir.glob("*.pkl"))
            for cache_file in cache_files:
                cache_file.unlink()
            logger.info(f"Cleared {len(cache_files)} cache files")
        except Exception as e:
            logger.error(f"Error clearing cache: {e}")


# Utility functions for batch processing
def process_documents_to_embeddings(documents: List[Document], model_type: str = "sentence_transformer") -> List[Dict[str, Any]]:
    """Process documents and generate embeddings"""
    generator = EmbeddingGenerator()
    return generator.embed_documents_batch(documents, model_type)


def process_chunks_to_embeddings(chunks: List[TextChunk], model_type: str = "sentence_transformer") -> List[Dict[str, Any]]:
    """Process chunks and generate embeddings"""
    generator = EmbeddingGenerator()
    return generator.embed_chunks(chunks, model_type) 
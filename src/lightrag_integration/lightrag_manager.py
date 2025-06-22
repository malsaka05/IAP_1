"""
LightRAG Manager for Forensic Psychiatry Documents
Integrates LightRAG with Ollama for local GraphRAG capabilities
"""

import asyncio
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger

try:
    from lightrag import LightRAG, QueryParam
    from lightrag.utils import EmbeddingFunc
    from lightrag.llm.ollama import ollama_model_complete, ollama_embed
    from lightrag.kg.shared_storage import initialize_pipeline_status
    LIGHTRAG_AVAILABLE = True
    logger.info("LightRAG successfully imported from lightrag-hku package")
except ImportError:
    logger.warning("LightRAG not installed. Using fallback implementation.")
    LIGHTRAG_AVAILABLE = False
    
    # Fallback classes for when LightRAG is not available
    class LightRAG:
        def __init__(self, *args, **kwargs):
            raise ImportError("LightRAG not available. Install with: pip install lightrag")
    
    class QueryParam:
        def __init__(self, mode="hybrid"):
            self.mode = mode

from ..utils.models import Document, TextChunk, DocumentType
from ..utils.config import get_lightrag_config, get_embedding_config
from ..utils.gpu_memory_manager import get_gpu_manager, auto_cleanup, memory_context
from ..embeddings.embedding_generator import EmbeddingGenerator


class LightRAGManager:
    """
    Manages LightRAG integration for forensic psychiatry documents.
    Provides advanced graph-based RAG capabilities with Portuguese language support.
    Uses LightRAG's built-in Ollama integration for completely local operation.
    Includes comprehensive GPU memory management for RTX 3090 optimization.
    """
    
    def __init__(self, working_dir: Optional[str] = None, llm_model: str = "gemma3:27b"):
        if not LIGHTRAG_AVAILABLE:
            raise ImportError("LightRAG is required. Install with: pip install lightrag")
        
        self.config = get_lightrag_config()
        self.embedding_config = get_embedding_config()
        
        # Set up working directory
        self.working_dir = working_dir or self.config.get('working_dir', './data/lightrag')
        Path(self.working_dir).mkdir(parents=True, exist_ok=True)
        
        # Ollama configuration
        self.llm_model = llm_model
        self.embedding_model = self.config.get('embedding', {}).get('model', 'nomic-embed-text:latest')
        
        # Initialize GPU memory manager
        self.gpu_manager = get_gpu_manager(memory_threshold=0.8)  # RTX 3090 optimization
        
        # Initialize LightRAG with proper Ollama integration
        self.rag = self._initialize_lightrag_with_ollama()
        self._initialized = False
        
        # Integration with our existing components
        self.embedding_generator = EmbeddingGenerator()
        
        logger.info(f"LightRAG Manager initialized with Ollama - Model: {self.llm_model}")
        logger.info(f"Working directory: {self.working_dir}")
        logger.info(f"GPU Memory Manager: {self.gpu_manager.device}")
    
    def _initialize_lightrag_with_ollama(self) -> LightRAG:
        """Initialize LightRAG with proper Ollama configuration as per official documentation"""
        
        # Clear GPU memory before initialization
        self.gpu_manager.clear_gpu_memory(force=True)
        
        # Create custom GPU-accelerated embedding function
        async def gpu_embedding_func(texts: List[str]) -> List[List[float]]:
            """Custom GPU-accelerated embedding function using our EmbeddingGenerator"""
            try:
                if isinstance(texts, str):
                    texts = [texts]
                
                # Use batch processing for better GPU utilization
                embeddings = self.embedding_generator.generate_batch_embeddings(
                    texts, 
                    model_type="sentence_transformer"
                )
                
                # Convert numpy arrays to lists
                embeddings_list = [emb.tolist() for emb in embeddings]
                
                logger.debug(f"🚀 Generated {len(embeddings_list)} GPU embeddings (batch), "
                           f"dimensions: {len(embeddings_list[0]) if embeddings_list else 0}")
                return embeddings_list
                
            except Exception as e:
                logger.error(f"GPU embedding function failed: {e}")
                # Fallback to Ollama embedding if GPU fails
                logger.warning("Falling back to CPU-based Ollama embeddings")
                try:
                    result = ollama_embed(
                        texts,
                        embed_model=self.embedding_model,
                        host="http://localhost:11434"
                    )
                    # Handle both sync and async ollama_embed
                    return await result if hasattr(result, '__await__') else result
                except Exception as fallback_e:
                    logger.error(f"Fallback embedding also failed: {fallback_e}")
                    # Return empty embeddings as last resort
                    return [[0.0] * 512 for _ in texts]
        
        # Initialize LightRAG with Ollama following the official pattern
        rag = LightRAG(
            working_dir=self.working_dir,
            llm_model_func=ollama_model_complete,  # Use LightRAG's built-in Ollama LLM function
            llm_model_name=self.llm_model,  # Set the model name
            llm_model_kwargs={
                "host": "http://localhost:11434",
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "top_k": 40,
                    "repeat_penalty": 1.1,
                    "num_ctx": 32768
                }
            },
            # Use our custom GPU-accelerated embedding function
            embedding_func=EmbeddingFunc(
                embedding_dim=512,  # Match our Sentence Transformer model dimensions
                max_token_size=8192,
                func=gpu_embedding_func  # Custom GPU function instead of ollama_embed
            ),
            # Optimize for Portuguese text and forensic psychiatry
            chunk_token_size=self.config.get('graph', {}).get('chunk_token_size', 1200),
            chunk_overlap_token_size=self.config.get('graph', {}).get('chunk_overlap_token_size', 100),
            llm_model_max_async=self.config.get('graph', {}).get('max_async', 4),
            llm_model_max_token_size=self.config.get('llm', {}).get('max_tokens', 32768),
            enable_llm_cache=self.config.get('graph', {}).get('enable_llm_cache', True),
            # Portuguese language optimization for forensic psychiatry
            addon_params={
                "language": "Portuguese",
                "entity_types": ["PESSOA", "DIAGNÓSTICO", "PROCEDIMENTO", "INSTITUIÇÃO", "MEDICAMENTO", "CONCEITO_LEGAL"]
            }
        )
        
        logger.info("🚀 LightRAG initialized with GPU-accelerated embeddings")
        return rag
    
    @auto_cleanup(cleanup_before=True, cleanup_after=True)
    async def initialize_async(self):
        """Initialize async components of LightRAG with GPU memory management"""
        if not self._initialized:
            try:
                # Check memory health before initialization
                health = self.gpu_manager.check_memory_health()
                if health["status"] == "critical":
                    logger.warning("GPU memory critical before initialization - forcing cleanup")
                    self.gpu_manager.clear_gpu_memory(force=True)
                
                # Initialize LightRAG storages
                await self.rag.initialize_storages()
                
                # Initialize pipeline status for document processing
                await initialize_pipeline_status()
                
                self._initialized = True
                logger.info("LightRAG async initialization completed with Ollama integration")
                
                # Log memory status after initialization
                memory_info = self.gpu_manager.get_gpu_memory_info()
                logger.info(f"GPU Memory after init: {memory_info['memory_usage_percent']:.1f}% used, "
                           f"{memory_info['memory_allocated']:.2f}GB allocated")
                
            except Exception as e:
                logger.error(f"Failed to initialize LightRAG async components: {e}")
                # Clear memory on failure
                self.gpu_manager.clear_gpu_memory(force=True)
                raise
    
    @auto_cleanup(cleanup_before=False, cleanup_after=True)
    async def insert_documents(self, documents: List[Document]) -> Dict[str, Any]:
        """
        Insert documents into LightRAG for graph-based indexing with GPU memory management
        
        Args:
            documents: List of Document objects to insert
            
        Returns:
            Dict with insertion results and statistics
        """
        if not self._initialized:
            await self.initialize_async()
        
        results = {
            "inserted_count": 0,
            "failed_count": 0,
            "total_chunks": 0,
            "errors": [],
            "memory_stats": {}
        }
        
        try:
            # Monitor memory before insertion
            memory_before = self.gpu_manager.monitor_memory_usage()
            logger.info(f"Memory before insertion: GPU {memory_before['memory_usage_percent']:.1f}%, "
                       f"CPU {memory_before['cpu_percent']:.1f}%")
            
            # Prepare document texts for LightRAG
            document_texts = []
            document_ids = []
            
            for doc in documents:
                # Combine document content with metadata for better context
                content_parts = [
                    f"Documento: {doc.source}",
                    f"Tipo: {doc.document_type.value}",
                    ""
                ]
                
                # Add main content
                if hasattr(doc, 'chunks') and doc.chunks:
                    # If document has chunks, combine them
                    full_text = "\n\n".join([chunk.content for chunk in doc.chunks])
                else:
                    # Use raw content
                    full_text = doc.content
                
                content_parts.append(full_text)
                
                # Add metadata if available
                if doc.metadata:
                    content_parts.extend([
                        "",
                        "Metadados:",
                        json.dumps(doc.metadata, ensure_ascii=False, indent=2)
                    ])
                
                document_texts.append("\n".join(content_parts))
                document_ids.append(str(doc.id))
                
                results["total_chunks"] += len(doc.chunks) if hasattr(doc, 'chunks') and doc.chunks else 1
            
            # Insert documents into LightRAG with memory monitoring
            logger.info(f"Inserting {len(document_texts)} documents into LightRAG...")
            
            # Use memory context for insertion
            with memory_context(cleanup_before=False, cleanup_after=False):
                # Use LightRAG's insert method with document IDs
                await self.rag.ainsert(document_texts, ids=document_ids)
            
            results["inserted_count"] = len(document_texts)
            
            # Monitor memory after insertion
            memory_after = self.gpu_manager.monitor_memory_usage()
            results["memory_stats"] = {
                "before": memory_before,
                "after": memory_after,
                "gpu_memory_change": memory_after['memory_usage_percent'] - memory_before['memory_usage_percent']
            }
            
            logger.info(f"Successfully inserted {results['inserted_count']} documents into LightRAG")
            logger.info(f"Memory after insertion: GPU {memory_after['memory_usage_percent']:.1f}%, "
                       f"CPU {memory_after['cpu_percent']:.1f}%")
            
        except Exception as e:
            logger.error(f"Failed to insert documents into LightRAG: {e}")
            results["failed_count"] = len(documents)
            results["errors"].append(str(e))
            # Force cleanup on error
            self.gpu_manager.clear_gpu_memory(force=True)
        
        return results
    
    # Alias for compatibility
    async def insert_documents_async(self, documents: List[Document]) -> Dict[str, Any]:
        """Alias for insert_documents for backward compatibility"""
        return await self.insert_documents(documents)
    
    @auto_cleanup(cleanup_before=False, cleanup_after=True)
    async def query(self, query: str, mode: str = "hybrid", **kwargs) -> Dict[str, Any]:
        """
        Query LightRAG with forensic psychiatry optimization and GPU memory management
        
        Args:
            query: Query string in Portuguese
            mode: Query mode (local, global, hybrid, naive)
            **kwargs: Additional query parameters
            
        Returns:
            Dict with query results and metadata
        """
        if not self._initialized:
            await self.initialize_async()
        
        try:
            # Monitor memory and CPU before query
            memory_before = self.gpu_manager.monitor_memory_usage()
            
            # Check if model might be running on CPU
            if memory_before['cpu_percent'] > 70 and memory_before['memory_usage_percent'] < 50:
                logger.warning(f"High CPU usage ({memory_before['cpu_percent']:.1f}%) with low GPU usage "
                              f"({memory_before['memory_usage_percent']:.1f}%) - model may be running on CPU")
                # Clear GPU memory to ensure model loads on GPU
                self.gpu_manager.clear_gpu_memory(force=True)
            
            # Create query parameters
            query_param = QueryParam(
                mode=mode,
                response_type="Multiple Paragraphs",
                **kwargs
            )
            
            logger.info(f"Querying LightRAG with mode: {mode}")
            logger.debug(f"Query: {query}")
            
            # Execute query with memory monitoring
            start_time = asyncio.get_event_loop().time()
            
            with memory_context(cleanup_before=False, cleanup_after=False):
                response = await self.rag.aquery(query, param=query_param)
            
            end_time = asyncio.get_event_loop().time()
            query_time = end_time - start_time
            
            # Monitor memory after query
            memory_after = self.gpu_manager.monitor_memory_usage()
            
            result = {
                "answer": response,
                "mode": mode,
                "query": query,
                "success": True,
                "metadata": {
                    "response_length": len(response) if response else 0,
                    "query_time_seconds": query_time,
                    "timestamp": end_time,
                    "memory_stats": {
                        "before": memory_before,
                        "after": memory_after,
                        "gpu_memory_change": memory_after['memory_usage_percent'] - memory_before['memory_usage_percent']
                    }
                }
            }
            
            logger.info(f"LightRAG query completed successfully (mode: {mode}, time: {query_time:.2f}s)")
            logger.info(f"Memory usage: GPU {memory_after['memory_usage_percent']:.1f}%, "
                       f"CPU {memory_after['cpu_percent']:.1f}%")
            
            return result
            
        except Exception as e:
            logger.error(f"LightRAG query failed: {e}")
            # Force cleanup on error
            self.gpu_manager.clear_gpu_memory(force=True)
            return {
                "answer": f"Erro na consulta: {str(e)}",
                "mode": mode,
                "query": query,
                "success": False,
                "error": str(e)
            }
    
    # Alias for compatibility
    async def query_async(self, query: str, mode: str = "hybrid", **kwargs) -> Dict[str, Any]:
        """Alias for query for backward compatibility"""
        return await self.query(query, mode, **kwargs)
    
    # Batch query method
    async def batch_query_async(self, queries: List[str], mode: str = "hybrid", **kwargs) -> List[Dict[str, Any]]:
        """Process multiple queries in batch"""
        results = []
        for query in queries:
            result = await self.query(query, mode, **kwargs)
            results.append(result)
        return results
    
    async def get_graph_statistics(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph including memory usage"""
        try:
            # Get memory health information
            memory_health = self.gpu_manager.check_memory_health()
            
            # This would require accessing LightRAG's internal storage
            # For now, return basic info with memory stats
            stats = {
                "working_dir": self.working_dir,
                "llm_model": self.llm_model,
                "embedding_model": self.embedding_model,
                "initialized": self._initialized,
                "memory_health": memory_health
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get graph statistics: {e}")
            return {"error": str(e)}
    
    def get_supported_modes(self) -> List[str]:
        """Get list of supported query modes"""
        return ["local", "global", "hybrid", "naive"]
    
    async def clear_cache(self):
        """Clear LightRAG cache and GPU memory"""
        try:
            # Clear LightRAG cache
            if hasattr(self.rag, 'aclear_cache'):
                await self.rag.aclear_cache()
                logger.info("LightRAG cache cleared")
            else:
                logger.warning("Cache clearing not supported in this LightRAG version")
            
            # Clear GPU memory
            self.gpu_manager.clear_gpu_memory(force=True)
            logger.info("GPU memory cleared")
            
        except Exception as e:
            logger.error(f"Failed to clear cache: {e}")
    
    async def finalize(self):
        """Clean up resources including GPU memory"""
        try:
            if self._initialized and hasattr(self.rag, 'finalize_storages'):
                await self.rag.finalize_storages()
                logger.info("LightRAG resources finalized")
            
            # Final GPU memory cleanup
            self.gpu_manager.clear_gpu_memory(force=True)
            logger.info("GPU memory cleared on finalization")
            
        except Exception as e:
            logger.error(f"Error finalizing LightRAG: {e}")
        finally:
            self._initialized = False


def create_lightrag_manager(working_dir: Optional[str] = None, 
                          llm_model: str = "gemma3:27b") -> LightRAGManager:
    """Factory function to create LightRAG manager with GPU optimization"""
    return LightRAGManager(working_dir=working_dir, llm_model=llm_model)


async def quick_rag_query(query: str, working_dir: Optional[str] = None) -> str:
    """Quick function for simple RAG queries with automatic cleanup"""
    manager = create_lightrag_manager(working_dir=working_dir)
    try:
        result = await manager.query(query)
        return result['answer']
    finally:
        await manager.finalize() 
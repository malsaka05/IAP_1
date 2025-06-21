"""
Processing pipeline for Forensic Psychiatry RAG System
Integrates LightRAG as primary engine with traditional RAG as fallback
Uses Ollama for completely local operation
"""

from typing import List, Dict, Any, Optional, Union
from pathlib import Path
from loguru import logger
from datetime import datetime
import asyncio

# Import traditional components (fallback)
from .ingestion.document_parser import DocumentParser
from .ingestion.text_chunker import TextChunker  
from .embeddings.embedding_generator import EmbeddingGenerator
from .utils.models import Document, TextChunk

# Import LightRAG components (primary)
from .lightrag_integration.lightrag_manager import LightRAGManager
from .utils.config import load_config


class ProcessingPipeline:
    """
    Enhanced processing pipeline with LightRAG as primary engine
    Traditional RAG components serve as fallback for comparison/redundancy
    """
    
    def __init__(self, 
                 use_lightrag_primary: bool = True,
                 llm_model: str = "gemma2:27b",
                 working_dir: Optional[str] = None):
        
        self.config = load_config()
        self.use_lightrag_primary = use_lightrag_primary
        
        # Initialize LightRAG (primary system)
        if use_lightrag_primary:
            self.lightrag_manager = LightRAGManager(
                working_dir=working_dir,
                llm_model=llm_model
            )
        else:
            self.lightrag_manager = None
        
        # Initialize traditional components (fallback/comparison)
        self.document_parser = DocumentParser()
        self.text_chunker = TextChunker()
        self.embedding_generator = EmbeddingGenerator()
        
        # Processing statistics
        self.stats = {
            'primary_engine': 'lightrag' if use_lightrag_primary else 'traditional',
            'documents_processed': 0,
            'processing_times': [],
            'errors_encountered': 0,
            'last_processing_time': None
        }
        
        logger.info(f"Processing pipeline initialized - Primary: {'LightRAG' if use_lightrag_primary else 'Traditional'}")
    
    async def process_single_document(self, 
                                    file_path: str, 
                                    model_type: str = "lightrag",
                                    include_traditional: bool = False) -> Dict[str, Any]:
        """
        Process a single document through the pipeline
        
        Args:
            file_path: Path to document
            model_type: "lightrag" (default) or "traditional"
            include_traditional: Whether to also process with traditional pipeline
        
        Returns:
            Processing results
        """
        start_time = datetime.now()
        
        try:
            logger.info(f"Processing document: {file_path}")
            
            # 1. Parse document (common step)
            document = self.document_parser.parse_document(file_path)
            logger.info(f"Document parsed: {document.id} ({document.document_type})")
            
            # 2. Validate document
            if not self.document_parser.validate_document(document):
                raise ValueError(f"Document validation failed for {file_path}")
            
            results = {
                'document': {
                    'id': document.id,
                    'type': document.document_type,
                    'source': document.source,
                    'content_length': len(document.content),
                    'language': document.language
                },
                'processing_info': {
                    'timestamp': datetime.now().isoformat(),
                    'primary_engine': self.stats['primary_engine'],
                    'pipeline_version': '2.0'
                }
            }
            
            # 3. Process with LightRAG (primary)
            if model_type == "lightrag" and self.lightrag_manager:
                lightrag_result = await self.lightrag_manager.insert_documents_async([document])
                results['lightrag_processing'] = lightrag_result
                logger.info(f"LightRAG processing completed for: {document.id}")
            
            # 4. Process with traditional pipeline (fallback/comparison)
            if model_type == "traditional" or include_traditional:
                traditional_result = await self._process_traditional_pipeline(document, model_type)
                results['traditional_processing'] = traditional_result
                logger.info(f"Traditional processing completed for: {document.id}")
            
            processing_time = (datetime.now() - start_time).total_seconds()
            results['processing_info']['processing_time'] = processing_time
            
            # Update statistics
            self.stats['documents_processed'] += 1
            self.stats['processing_times'].append(processing_time)
            self.stats['last_processing_time'] = datetime.now().isoformat()
            
            logger.info(f"Document processing completed successfully: {document.id} in {processing_time:.2f}s")
            return results
            
        except Exception as e:
            self.stats['errors_encountered'] += 1
            logger.error(f"Error processing document {file_path}: {e}")
            raise
    
    async def _process_traditional_pipeline(self, document: Document, model_type: str) -> Dict[str, Any]:
        """Process document through traditional RAG pipeline"""
        
        try:
            # Chunk document
            chunks = self.text_chunker.chunk_document(document)
            logger.debug(f"Document chunked into {len(chunks)} chunks")
            
            # Generate embeddings for chunks
            chunk_embeddings = self.embedding_generator.embed_chunks(chunks, model_type)
            
            # Generate document-level embedding
            document_embedding = self.embedding_generator.embed_document(document, model_type)
            
            return {
                'chunks': {
                    'count': len(chunks),
                    'embeddings': chunk_embeddings,
                    'statistics': self.text_chunker.get_chunk_statistics(chunks)
                },
                'document_embedding': document_embedding,
                'method': 'traditional_rag'
            }
            
        except Exception as e:
            logger.error(f"Traditional pipeline processing failed: {e}")
            return {
                'error': str(e),
                'method': 'traditional_rag'
            }
    
    async def process_multiple_documents(self, 
                                       file_paths: List[str], 
                                       model_type: str = "lightrag",
                                       include_traditional: bool = False) -> List[Dict[str, Any]]:
        """
        Process multiple documents through the pipeline
        
        Args:
            file_paths: List of file paths
            model_type: Primary processing type
            include_traditional: Whether to include traditional processing
        
        Returns:
            List of processing results
        """
        results = []
        total_files = len(file_paths)
        
        logger.info(f"Processing {total_files} documents with {model_type} pipeline")
        
        # Process documents
        for i, file_path in enumerate(file_paths, 1):
            try:
                result = await self.process_single_document(
                    file_path, 
                    model_type, 
                    include_traditional
                )
                results.append(result)
                logger.info(f"Processed {i}/{total_files}: {file_path}")
                
            except Exception as e:
                logger.error(f"Failed to process {file_path}: {e}")
                # Add error result
                results.append({
                    'document': {'source': file_path},
                    'error': str(e),
                    'processing_info': {
                        'timestamp': datetime.now().isoformat(),
                        'success': False
                    }
                })
                continue
        
        successful_results = [r for r in results if 'error' not in r]
        logger.info(f"Batch processing completed: {len(successful_results)}/{total_files} successful")
        return results
    
    async def process_directory(self, 
                              directory_path: str, 
                              model_type: str = "lightrag", 
                              recursive: bool = True,
                              include_traditional: bool = False) -> List[Dict[str, Any]]:
        """
        Process all supported documents in a directory
        
        Args:
            directory_path: Directory path
            model_type: Primary processing type
            recursive: Search subdirectories
            include_traditional: Include traditional processing
        
        Returns:
            List of processing results
        """
        directory = Path(directory_path)
        
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        # Get supported file extensions
        supported_formats = self.document_parser.supported_formats
        
        # Find all supported files
        file_paths = []
        
        if recursive:
            for ext in supported_formats:
                file_paths.extend(directory.rglob(f"*.{ext}"))
        else:
            for ext in supported_formats:
                file_paths.extend(directory.glob(f"*.{ext}"))
        
        # Convert to strings
        file_paths = [str(path) for path in file_paths]
        
        logger.info(f"Found {len(file_paths)} supported files in {directory_path}")
        
        if not file_paths:
            logger.warning(f"No supported files found in {directory_path}")
            return []
        
        return await self.process_multiple_documents(file_paths, model_type, include_traditional)
    
    async def query_knowledge_base(self, 
                                 query: str,
                                 mode: str = "hybrid",
                                 use_lightrag: bool = True,
                                 include_traditional: bool = False) -> Dict[str, Any]:
        """
        Query the knowledge base using LightRAG or traditional methods
        
        Args:
            query: Query text
            mode: LightRAG query mode (naive, local, global, hybrid)
            use_lightrag: Use LightRAG for querying
            include_traditional: Also query traditional system
        
        Returns:
            Query results
        """
        start_time = datetime.now()
        results = {
            'query': query,
            'timestamp': datetime.now().isoformat()
        }
        
        try:
            # Query with LightRAG (primary)
            if use_lightrag and self.lightrag_manager:
                lightrag_result = await self.lightrag_manager.query_async(query, mode)
                results['lightrag_result'] = lightrag_result
                logger.info(f"LightRAG query completed in mode: {mode}")
            
            # Query with traditional system (fallback/comparison)
            if include_traditional:
                traditional_result = await self._query_traditional_system(query)
                results['traditional_result'] = traditional_result
                logger.info("Traditional query completed")
            
            query_time = (datetime.now() - start_time).total_seconds()
            results['processing_time'] = query_time
            
            return results
            
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            results['error'] = str(e)
            results['processing_time'] = (datetime.now() - start_time).total_seconds()
            return results
    
    async def _query_traditional_system(self, query: str) -> Dict[str, Any]:
        """Query traditional RAG system (placeholder for now)"""
        # This would implement traditional vector search
        # For now, return a placeholder
        return {
            'method': 'traditional_vector_search',
            'result': 'Traditional RAG query result would be implemented here',
            'note': 'This would integrate with ChromaDB/existing vector storage'
        }
    
    def compare_processing_methods(self, file_path: str) -> Dict[str, Any]:
        """
        Compare LightRAG vs traditional processing for a single document
        
        Args:
            file_path: Path to document
        
        Returns:
            Comparison results
        """
        async def run_comparison():
            start_time = datetime.now()
            
            # Process with both methods
            lightrag_result = await self.process_single_document(
                file_path, "lightrag", include_traditional=False
            )
            
            traditional_result = await self.process_single_document(
                file_path, "traditional", include_traditional=False
            )
            
            comparison_time = (datetime.now() - start_time).total_seconds()
            
            return {
                'file_path': file_path,
                'lightrag_result': lightrag_result,
                'traditional_result': traditional_result,
                'comparison': {
                    'total_time': comparison_time,
                    'lightrag_time': lightrag_result.get('processing_info', {}).get('processing_time', 0),
                    'traditional_time': traditional_result.get('processing_info', {}).get('processing_time', 0),
                    'lightrag_successful': 'error' not in lightrag_result,
                    'traditional_successful': 'error' not in traditional_result
                },
                'timestamp': datetime.now().isoformat()
            }
        
        return asyncio.run(run_comparison())
    
    def get_pipeline_statistics(self) -> Dict[str, Any]:
        """Get comprehensive pipeline statistics"""
        
        # Calculate averages
        avg_processing_time = 0
        if self.stats['processing_times']:
            avg_processing_time = sum(self.stats['processing_times']) / len(self.stats['processing_times'])
        
        stats = {
            'pipeline_config': {
                'primary_engine': self.stats['primary_engine'],
                'lightrag_enabled': self.lightrag_manager is not None,
                'supported_formats': self.document_parser.supported_formats
            },
            'processing_stats': {
                'documents_processed': self.stats['documents_processed'],
                'errors_encountered': self.stats['errors_encountered'],
                'average_processing_time': avg_processing_time,
                'total_processing_time': sum(self.stats['processing_times']),
                'last_processing_time': self.stats['last_processing_time']
            },
            'component_stats': {
                'document_parser': True,
                'text_chunker': True,
                'embedding_generator': True,
                'lightrag_manager': self.lightrag_manager is not None
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Add LightRAG specific statistics
        if self.lightrag_manager:
            lightrag_stats = self.lightrag_manager.get_graph_statistics()
            stats['lightrag_stats'] = lightrag_stats
        
        # Add embedding generator statistics
        embedding_stats = self.embedding_generator.get_embedding_stats()
        stats['embedding_stats'] = embedding_stats
        
        return stats
    
    async def health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check"""
        
        health = {
            'overall_status': 'healthy',
            'components': {},
            'timestamp': datetime.now().isoformat()
        }
        
        try:
            # Check LightRAG manager
            if self.lightrag_manager:
                if not self.lightrag_manager._initialized:
                    await self.lightrag_manager.initialize_async()
                
                health['components']['lightrag_manager'] = {
                    'status': 'healthy',
                    'initialized': self.lightrag_manager._initialized
                }
            else:
                health['components']['lightrag_manager'] = {
                    'status': 'disabled',
                    'note': 'LightRAG not enabled'
                }
            
            # Check traditional components
            health['components']['document_parser'] = {
                'status': 'healthy',
                'supported_formats': len(self.document_parser.supported_formats)
            }
            
            health['components']['text_chunker'] = {
                'status': 'healthy',
                'chunk_config': {
                    'max_size': self.text_chunker.max_chunk_size,
                    'overlap': self.text_chunker.overlap_size
                }
            }
            
            health['components']['embedding_generator'] = {
                'status': 'healthy',
                'cache_enabled': hasattr(self.embedding_generator, 'cache_enabled')
            }
            
        except Exception as e:
            health['overall_status'] = 'unhealthy'
            health['error'] = str(e)
        
        return health
    
    def clear_caches(self):
        """Clear all caches in the pipeline"""
        try:
            # Clear traditional embedding caches
            self.embedding_generator.clear_cache()
            
            # Clear LightRAG caches if available
            if self.lightrag_manager:
                # LightRAG caching is handled internally
                pass
            
            logger.info("Pipeline caches cleared")
        except Exception as e:
            logger.error(f"Error clearing caches: {e}")


# Factory functions for easy pipeline creation
def create_lightrag_pipeline(llm_model: str = "gemma2:27b", 
                           working_dir: Optional[str] = None) -> ProcessingPipeline:
    """Create a pipeline with LightRAG as primary engine"""
    return ProcessingPipeline(
        use_lightrag_primary=True,
        llm_model=llm_model,
        working_dir=working_dir
    )


def create_traditional_pipeline() -> ProcessingPipeline:
    """Create a pipeline with traditional RAG components only"""
    return ProcessingPipeline(use_lightrag_primary=False)


def create_hybrid_pipeline(llm_model: str = "gemma2:27b", 
                         working_dir: Optional[str] = None) -> ProcessingPipeline:
    """Create a pipeline with both LightRAG and traditional components"""
    return ProcessingPipeline(
        use_lightrag_primary=True,
        llm_model=llm_model,
        working_dir=working_dir
    )


# Utility functions for easy access
async def process_document_with_lightrag(file_path: str, 
                                       llm_model: str = "gemma2:27b",
                                       working_dir: Optional[str] = None) -> Dict[str, Any]:
    """Process a single document using LightRAG"""
    pipeline = create_lightrag_pipeline(llm_model, working_dir)
    return await pipeline.process_single_document(file_path, "lightrag")


async def process_documents_batch_lightrag(file_paths: List[str], 
                                         llm_model: str = "gemma2:27b",
                                         working_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """Process multiple documents using LightRAG"""
    pipeline = create_lightrag_pipeline(llm_model, working_dir)
    return await pipeline.process_multiple_documents(file_paths, "lightrag")


async def process_directory_with_lightrag(directory_path: str, 
                                        llm_model: str = "gemma2:27b",
                                        working_dir: Optional[str] = None,
                                        recursive: bool = True) -> List[Dict[str, Any]]:
    """Process all documents in a directory using LightRAG"""
    pipeline = create_lightrag_pipeline(llm_model, working_dir)
    return await pipeline.process_directory(directory_path, "lightrag", recursive)


async def query_with_lightrag(query: str,
                            mode: str = "hybrid",
                            llm_model: str = "gemma2:27b",
                            working_dir: Optional[str] = None) -> Dict[str, Any]:
    """Query the knowledge base using LightRAG"""
    pipeline = create_lightrag_pipeline(llm_model, working_dir)
    return await pipeline.query_knowledge_base(query, mode, use_lightrag=True) 
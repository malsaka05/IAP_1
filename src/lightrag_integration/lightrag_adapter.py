"""
LightRAG Adapter for Forensic Psychiatry RAG System
Bridges our existing Brazilian Portuguese medical/legal document system with LightRAG
"""

import asyncio
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
from loguru import logger
from datetime import datetime

from .lightrag_manager import LightRAGManager
from ..utils.models import Document, TextChunk, DocumentType
from ..document_parsing.document_parser import DocumentParser
from ..text_processing.text_chunker import TextChunker
from ..embeddings.embedding_generator import EmbeddingGenerator
from ..vector_store.collection_manager import CollectionManager
from ..knowledge_graph.graph_manager import GraphManager
from ..utils.config import load_config


class LightRAGAdapter:
    """
    Adapter that integrates our existing forensic psychiatry system with LightRAG.
    Provides seamless transition while maintaining compatibility with existing components.
    """
    
    def __init__(self, 
                 working_dir: Optional[str] = None,
                 llm_model: str = "gpt-4o-mini",
                 use_legacy_components: bool = True):
        
        self.config = load_config()
        
        # Initialize LightRAG Manager
        self.lightrag_manager = LightRAGManager(working_dir, llm_model)
        
        # Optionally maintain legacy components for compatibility
        self.use_legacy_components = use_legacy_components
        
        if use_legacy_components:
            self.document_parser = DocumentParser()
            self.text_chunker = TextChunker()
            self.embedding_generator = EmbeddingGenerator()
            self.collection_manager = CollectionManager()
            self.graph_manager = GraphManager()
            logger.info("Legacy components initialized for compatibility")
        
        logger.info("LightRAG Adapter initialized")
    
    async def process_documents_hybrid(self, 
                                     documents: List[Document],
                                     use_lightrag: bool = True,
                                     use_legacy: bool = False) -> Dict[str, Any]:
        """
        Process documents using both LightRAG and legacy systems for comparison.
        
        Args:
            documents: List of documents to process
            use_lightrag: Whether to use LightRAG processing
            use_legacy: Whether to use legacy processing
        
        Returns:
            Processing results from both systems
        """
        results = {
            'total_documents': len(documents),
            'lightrag_results': None,
            'legacy_results': None,
            'comparison': None,
            'processing_time': {},
            'timestamp': datetime.now().isoformat()
        }
        
        # Process with LightRAG
        if use_lightrag:
            try:
                start_time = datetime.now()
                lightrag_results = await self.lightrag_manager.insert_documents_async(documents)
                lightrag_time = (datetime.now() - start_time).total_seconds()
                
                results['lightrag_results'] = lightrag_results
                results['processing_time']['lightrag'] = lightrag_time
                
                logger.info(f"LightRAG processing completed in {lightrag_time:.2f}s")
                
            except Exception as e:
                logger.error(f"LightRAG processing failed: {e}")
                results['lightrag_results'] = {'error': str(e)}
        
        # Process with legacy system
        if use_legacy and self.use_legacy_components:
            try:
                start_time = datetime.now()
                legacy_results = await self._process_documents_legacy(documents)
                legacy_time = (datetime.now() - start_time).total_seconds()
                
                results['legacy_results'] = legacy_results
                results['processing_time']['legacy'] = legacy_time
                
                logger.info(f"Legacy processing completed in {legacy_time:.2f}s")
                
            except Exception as e:
                logger.error(f"Legacy processing failed: {e}")
                results['legacy_results'] = {'error': str(e)}
        
        # Generate comparison if both systems were used
        if results['lightrag_results'] and results['legacy_results']:
            results['comparison'] = self._compare_processing_results(
                results['lightrag_results'], 
                results['legacy_results']
            )
        
        return results
    
    async def _process_documents_legacy(self, documents: List[Document]) -> Dict[str, Any]:
        """Process documents using legacy pipeline"""
        
        results = {
            'total_documents': len(documents),
            'successful_chunks': 0,
            'total_chunks': 0,
            'embeddings_generated': 0,
            'graph_entities': 0,
            'errors': []
        }
        
        for doc in documents:
            try:
                # Chunk the document
                chunks = self.text_chunker.chunk_document(doc)
                results['total_chunks'] += len(chunks)
                
                # Store in vector database
                for chunk in chunks:
                    try:
                        # Generate embeddings
                        embeddings = self.embedding_generator.generate_embeddings(
                            chunk.content, 
                            model_name="biobert"
                        )
                        
                        # Store in ChromaDB
                        await self.collection_manager.store_chunk_async(chunk, embeddings['biobert'])
                        results['successful_chunks'] += 1
                        results['embeddings_generated'] += 1
                        
                    except Exception as e:
                        results['errors'].append(f"Chunk processing error: {str(e)}")
                
                # Extract entities for knowledge graph
                try:
                    entities = self.graph_manager.extract_entities_from_document(doc)
                    results['graph_entities'] += len(entities)
                except Exception as e:
                    results['errors'].append(f"Entity extraction error: {str(e)}")
                
            except Exception as e:
                results['errors'].append(f"Document {doc.id} processing error: {str(e)}")
        
        return results
    
    def _compare_processing_results(self, lightrag_results: Dict, legacy_results: Dict) -> Dict[str, Any]:
        """Compare processing results between LightRAG and legacy systems"""
        
        comparison = {
            'lightrag_success_rate': 0.0,
            'legacy_success_rate': 0.0,
            'performance_comparison': {},
            'recommendation': ''
        }
        
        # Calculate success rates
        if lightrag_results.get('total_documents', 0) > 0:
            comparison['lightrag_success_rate'] = (
                lightrag_results.get('successful_insertions', 0) / 
                lightrag_results.get('total_documents', 1)
            )
        
        if legacy_results.get('total_documents', 0) > 0:
            comparison['legacy_success_rate'] = (
                legacy_results.get('successful_chunks', 0) / 
                max(legacy_results.get('total_chunks', 1), 1)
            )
        
        # Performance analysis
        comparison['performance_comparison'] = {
            'lightrag': {
                'documents_processed': lightrag_results.get('successful_insertions', 0),
                'errors': len(lightrag_results.get('errors', []))
            },
            'legacy': {
                'chunks_processed': legacy_results.get('successful_chunks', 0),
                'embeddings_generated': legacy_results.get('embeddings_generated', 0),
                'graph_entities': legacy_results.get('graph_entities', 0),
                'errors': len(legacy_results.get('errors', []))
            }
        }
        
        # Generate recommendation
        if comparison['lightrag_success_rate'] > comparison['legacy_success_rate']:
            comparison['recommendation'] = "LightRAG shows better performance"
        elif comparison['legacy_success_rate'] > comparison['lightrag_success_rate']:
            comparison['recommendation'] = "Legacy system shows better performance"
        else:
            comparison['recommendation'] = "Both systems show similar performance"
        
        return comparison
    
    async def query_hybrid(self, 
                          query: str, 
                          mode: str = "hybrid",
                          compare_with_legacy: bool = False) -> Dict[str, Any]:
        """
        Query using LightRAG with optional legacy system comparison
        
        Args:
            query: The query string in Portuguese
            mode: LightRAG query mode (naive, local, global, hybrid)
            compare_with_legacy: Whether to compare with legacy system
        
        Returns:
            Query results and optional comparison
        """
        
        results = {
            'query': query,
            'lightrag_response': None,
            'legacy_response': None,
            'comparison': None,
            'processing_time': {},
            'timestamp': datetime.now().isoformat()
        }
        
        # Query with LightRAG
        try:
            start_time = datetime.now()
            lightrag_result = await self.lightrag_manager.query_async(query, mode)
            lightrag_time = (datetime.now() - start_time).total_seconds()
            
            results['lightrag_response'] = lightrag_result
            results['processing_time']['lightrag'] = lightrag_time
            
        except Exception as e:
            logger.error(f"LightRAG query failed: {e}")
            results['lightrag_response'] = {'error': str(e)}
        
        # Query with legacy system if requested
        if compare_with_legacy and self.use_legacy_components:
            try:
                start_time = datetime.now()
                legacy_result = await self._query_legacy_system(query)
                legacy_time = (datetime.now() - start_time).total_seconds()
                
                results['legacy_response'] = legacy_result
                results['processing_time']['legacy'] = legacy_time
                
            except Exception as e:
                logger.error(f"Legacy query failed: {e}")
                results['legacy_response'] = {'error': str(e)}
        
        # Compare results if both available
        if results['lightrag_response'] and results['legacy_response']:
            results['comparison'] = self._compare_query_results(
                results['lightrag_response'],
                results['legacy_response']
            )
        
        return results
    
    async def _query_legacy_system(self, query: str) -> Dict[str, Any]:
        """Query using legacy hybrid GraphRAG system"""
        
        try:
            from ..knowledge_graph.graph_query_engine import GraphQueryEngine
            
            # Initialize legacy query engine
            query_engine = GraphQueryEngine(
                collection_manager=self.collection_manager,
                graph_manager=self.graph_manager,
                embedding_generator=self.embedding_generator
            )
            
            # Perform hybrid query
            results = await query_engine.hybrid_query_async(
                query=query,
                top_k=10,
                similarity_threshold=0.3
            )
            
            return {
                'response': results.get('response_text', ''),
                'context_chunks': len(results.get('filtered_chunks', [])),
                'entities_found': len(results.get('entities', [])),
                'similarity_scores': [chunk.get('similarity', 0) for chunk in results.get('filtered_chunks', [])],
                'explanation': results.get('explanation', '')
            }
            
        except Exception as e:
            logger.error(f"Legacy query system error: {e}")
            return {'error': str(e)}
    
    def _compare_query_results(self, lightrag_result: Dict, legacy_result: Dict) -> Dict[str, Any]:
        """Compare query results between systems"""
        
        comparison = {
            'response_lengths': {
                'lightrag': len(lightrag_result.get('response', '')),
                'legacy': len(legacy_result.get('response', ''))
            },
            'processing_times': {
                'lightrag': lightrag_result.get('processing_time_seconds', 0),
                'legacy': 0  # Would be calculated in calling function
            },
            'features': {
                'lightrag': {
                    'mode': lightrag_result.get('mode', 'unknown'),
                    'graph_based': True,
                    'entity_extraction': True
                },
                'legacy': {
                    'context_chunks': legacy_result.get('context_chunks', 0),
                    'entities_found': legacy_result.get('entities_found', 0),
                    'has_explanation': bool(legacy_result.get('explanation'))
                }
            }
        }
        
        return comparison
    
    def migrate_from_legacy_to_lightrag(self) -> Dict[str, Any]:
        """
        Migrate existing data from legacy ChromaDB and knowledge graph to LightRAG
        """
        
        migration_results = {
            'status': 'started',
            'documents_migrated': 0,
            'chunks_processed': 0,
            'errors': [],
            'recommendations': []
        }
        
        try:
            if not self.use_legacy_components:
                migration_results['status'] = 'failed'
                migration_results['errors'].append("Legacy components not available")
                return migration_results
            
            # TODO: Implement migration logic
            # 1. Extract documents from ChromaDB collections
            # 2. Reconstruct full documents from chunks
            # 3. Insert into LightRAG
            
            migration_results['status'] = 'not_implemented'
            migration_results['recommendations'].append(
                "Migration requires manual document re-processing through LightRAG"
            )
            
        except Exception as e:
            migration_results['status'] = 'failed'
            migration_results['errors'].append(str(e))
        
        return migration_results
    
    def get_system_comparison(self) -> Dict[str, Any]:
        """Get a detailed comparison between LightRAG and legacy systems"""
        
        comparison = {
            'lightrag': {
                'advantages': [
                    "Advanced graph-based RAG with proven performance",
                    "Built-in entity extraction and relationship modeling",
                    "Multiple query modes (naive, local, global, hybrid)",
                    "Optimized for large-scale document processing",
                    "Active development and community support"
                ],
                'limitations': [
                    "Requires OpenAI API for optimal performance",
                    "Less customizable entity extraction patterns",
                    "Learning curve for Portuguese optimization"
                ],
                'status': 'available' if self.lightrag_manager else 'not_available'
            },
            'legacy_system': {
                'advantages': [
                    "Fully customized for Brazilian Portuguese forensic psychiatry",
                    "Specialized entity patterns for medical/legal terminology",
                    "Local embedding models (BioBERT + Sentence Transformers)",
                    "Detailed explainability and context poisoning prevention",
                    "ChromaDB integration with document type classification"
                ],
                'limitations': [
                    "More complex architecture to maintain",
                    "Requires separate components coordination",
                    "May have performance limitations at scale"
                ],
                'status': 'available' if self.use_legacy_components else 'not_available'
            },
            'recommendation': "Use LightRAG for new deployments, maintain legacy for specialized forensic psychiatry features"
        }
        
        return comparison
    
    async def benchmark_systems(self, 
                               test_documents: List[Document],
                               test_queries: List[str]) -> Dict[str, Any]:
        """
        Benchmark both systems with test documents and queries
        """
        
        benchmark_results = {
            'test_setup': {
                'total_documents': len(test_documents),
                'total_queries': len(test_queries),
                'timestamp': datetime.now().isoformat()
            },
            'processing_benchmark': None,
            'query_benchmark': None,
            'overall_comparison': None
        }
        
        # Benchmark document processing
        if test_documents:
            processing_results = await self.process_documents_hybrid(
                test_documents,
                use_lightrag=True,
                use_legacy=self.use_legacy_components
            )
            benchmark_results['processing_benchmark'] = processing_results
        
        # Benchmark querying
        if test_queries:
            query_results = []
            for query in test_queries:
                result = await self.query_hybrid(
                    query,
                    compare_with_legacy=self.use_legacy_components
                )
                query_results.append(result)
            
            benchmark_results['query_benchmark'] = {
                'total_queries': len(test_queries),
                'results': query_results
            }
        
        # Generate overall comparison
        benchmark_results['overall_comparison'] = self._generate_benchmark_summary(
            benchmark_results
        )
        
        return benchmark_results
    
    def _generate_benchmark_summary(self, benchmark_results: Dict) -> Dict[str, Any]:
        """Generate summary of benchmark results"""
        
        summary = {
            'processing_winner': 'unknown',
            'query_winner': 'unknown',
            'performance_analysis': {},
            'recommendations': []
        }
        
        # Analyze processing performance
        processing = benchmark_results.get('processing_benchmark')
        if processing and processing.get('comparison'):
            if 'LightRAG shows better performance' in processing['comparison'].get('recommendation', ''):
                summary['processing_winner'] = 'lightrag'
            elif 'Legacy system shows better performance' in processing['comparison'].get('recommendation', ''):
                summary['processing_winner'] = 'legacy'
        
        # Analyze query performance
        query_benchmark = benchmark_results.get('query_benchmark')
        if query_benchmark:
            lightrag_times = []
            legacy_times = []
            
            for result in query_benchmark.get('results', []):
                if result.get('processing_time', {}).get('lightrag'):
                    lightrag_times.append(result['processing_time']['lightrag'])
                if result.get('processing_time', {}).get('legacy'):
                    legacy_times.append(result['processing_time']['legacy'])
            
            if lightrag_times and legacy_times:
                avg_lightrag = sum(lightrag_times) / len(lightrag_times)
                avg_legacy = sum(legacy_times) / len(legacy_times)
                
                if avg_lightrag < avg_legacy:
                    summary['query_winner'] = 'lightrag'
                else:
                    summary['query_winner'] = 'legacy'
                
                summary['performance_analysis'] = {
                    'avg_lightrag_query_time': avg_lightrag,
                    'avg_legacy_query_time': avg_legacy,
                    'lightrag_queries': len(lightrag_times),
                    'legacy_queries': len(legacy_times)
                }
        
        # Generate recommendations
        if summary['processing_winner'] == 'lightrag' and summary['query_winner'] == 'lightrag':
            summary['recommendations'].append("LightRAG shows superior performance across all metrics")
        elif summary['processing_winner'] == 'legacy' and summary['query_winner'] == 'legacy':
            summary['recommendations'].append("Legacy system shows superior performance across all metrics")
        else:
            summary['recommendations'].append("Mixed performance - consider hybrid approach or specific use cases")
        
        return summary


# Utility functions for easy integration
async def quick_lightrag_setup(documents: List[Document], 
                              working_dir: Optional[str] = None) -> LightRAGAdapter:
    """Quick setup function for LightRAG with documents"""
    
    adapter = LightRAGAdapter(working_dir=working_dir, use_legacy_components=False)
    await adapter.process_documents_hybrid(documents, use_lightrag=True, use_legacy=False)
    return adapter


def create_forensic_lightrag_adapter(working_dir: Optional[str] = None,
                                   llm_model: str = "gpt-4o-mini",
                                   include_legacy: bool = True) -> LightRAGAdapter:
    """Create a LightRAG adapter optimized for forensic psychiatry"""
    
    return LightRAGAdapter(
        working_dir=working_dir,
        llm_model=llm_model,
        use_legacy_components=include_legacy
    ) 
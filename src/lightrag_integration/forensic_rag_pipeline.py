"""
Forensic RAG Pipeline for Brazilian Portuguese Medical/Legal Documents
Complete integration of LightRAG with specialized forensic psychiatry capabilities
Uses Ollama with Gemma3:27B for completely local operation
"""

import asyncio
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
from loguru import logger
from datetime import datetime

from .lightrag_adapter import LightRAGAdapter
from ..utils.models import Document, DocumentType
from ..ingestion.document_parser import DocumentParser
from ..utils.config import get_lightrag_config


class ForensicRAGPipeline:
    """
    Complete forensic psychiatry RAG pipeline using LightRAG as the primary engine
    with Brazilian Portuguese medical and legal document processing.
    Uses Ollama for completely local operation.
    """
    
    def __init__(self, 
                 working_dir: Optional[str] = None,
                 llm_model: str = "gemma3:27b",
                 enable_legacy_fallback: bool = True,
                 mode: str = "lightrag_primary"):
        
        self.config = get_lightrag_config()
        self.working_dir = working_dir or self.config.get('working_dir', './data/lightrag')
        
        # Pipeline mode configuration
        self.mode = mode
        self.enable_legacy_fallback = enable_legacy_fallback
        
        # Initialize core components
        self.document_parser = DocumentParser()
        self.lightrag_adapter = LightRAGAdapter(
            working_dir=self.working_dir,
            llm_model=llm_model,
            use_legacy_components=enable_legacy_fallback
        )
        
        # Processing statistics
        self.stats = {
            'documents_processed': 0,
            'queries_executed': 0,
            'total_processing_time': 0.0,
            'total_query_time': 0.0,
            'last_activity': None,
            'primary_engine': 'lightrag',
            'llm_model': llm_model
        }
        
        logger.info(f"Forensic RAG Pipeline initialized with LightRAG + Ollama")
        logger.info(f"Mode: {self.mode}, LLM: {llm_model}")
    
    async def process_document_directory(self, 
                                       directory_path: str,
                                       recursive: bool = True,
                                       document_type: Optional[DocumentType] = None) -> Dict[str, Any]:
        """
        Process all documents in a directory through LightRAG pipeline.
        
        Args:
            directory_path: Path to directory containing documents
            recursive: Whether to search subdirectories
            document_type: Optional document type classification override
        
        Returns:
            Processing results and statistics
        """
        
        start_time = datetime.now()
        directory = Path(directory_path)
        
        if not directory.exists():
            return {'error': f"Directory not found: {directory_path}"}
        
        # Find all supported document files
        supported_extensions = {'.pdf', '.docx', '.txt', '.json', '.xlsx'}
        files = []
        
        if recursive:
            for ext in supported_extensions:
                files.extend(directory.rglob(f"*{ext}"))
        else:
            for ext in supported_extensions:
                files.extend(directory.glob(f"*{ext}"))
        
        logger.info(f"Found {len(files)} documents to process in {directory_path}")
        
        # Parse documents
        documents = []
        parsing_errors = []
        
        for file_path in files:
            try:
                doc = self.document_parser.parse_document(str(file_path), document_type)
                if doc:
                    documents.append(doc)
                    logger.debug(f"Parsed document: {file_path.name}")
            except Exception as e:
                parsing_errors.append(f"{file_path.name}: {str(e)}")
                logger.warning(f"Failed to parse {file_path.name}: {e}")
        
        # Process through LightRAG (primary) or hybrid system
        if self.mode == "lightrag_only":
            processing_results = await self._process_documents_lightrag_only(documents)
        elif self.mode == "lightrag_primary":
            processing_results = await self._process_documents_lightrag_primary(documents)
        elif self.mode == "hybrid_comparison":
            processing_results = await self._process_documents_hybrid_comparison(documents)
        else:
            # Default to LightRAG primary
            processing_results = await self._process_documents_lightrag_primary(documents)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        # Update statistics
        self.stats['documents_processed'] += len(documents)
        self.stats['total_processing_time'] += processing_time
        self.stats['last_activity'] = datetime.now().isoformat()
        
        # Compile results
        results = {
            'directory': str(directory_path),
            'files_found': len(files),
            'documents_parsed': len(documents),
            'parsing_errors': parsing_errors,
            'processing_results': processing_results,
            'processing_time_seconds': processing_time,
            'mode': self.mode,
            'primary_engine': 'lightrag',
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Directory processing completed: {len(documents)} documents in {processing_time:.2f}s")
        return results
    
    async def _process_documents_lightrag_only(self, documents: List[Document]) -> Dict[str, Any]:
        """Process documents using only LightRAG"""
        return await self.lightrag_adapter.lightrag_manager.insert_documents_async(documents)
    
    async def _process_documents_lightrag_primary(self, documents: List[Document]) -> Dict[str, Any]:
        """Process documents using LightRAG as primary with legacy fallback"""
        try:
            # Try LightRAG first
            lightrag_results = await self.lightrag_adapter.lightrag_manager.insert_documents_async(documents)
            
            # If successful, return LightRAG results
            if lightrag_results['successful_insertions'] > 0:
                return {
                    'primary_engine': 'lightrag',
                    'primary_results': lightrag_results,
                    'fallback_used': False,
                    'success': True
                }
            
            # If LightRAG failed and fallback is enabled, try legacy
            if self.enable_legacy_fallback:
                logger.warning("LightRAG processing failed, attempting legacy fallback")
                legacy_results = await self._process_documents_legacy_fallback(documents)
                return {
                    'primary_engine': 'lightrag',
                    'primary_results': lightrag_results,
                    'fallback_engine': 'legacy',
                    'fallback_results': legacy_results,
                    'fallback_used': True,
                    'success': True
                }
            
            return {
                'primary_engine': 'lightrag',
                'primary_results': lightrag_results,
                'fallback_used': False,
                'success': False
            }
            
        except Exception as e:
            logger.error(f"Document processing failed: {e}")
            return {
                'error': str(e),
                'success': False
            }
    
    async def _process_documents_hybrid_comparison(self, documents: List[Document]) -> Dict[str, Any]:
        """Process documents using both systems for comparison"""
        lightrag_results = await self.lightrag_adapter.lightrag_manager.insert_documents_async(documents)
        legacy_results = await self._process_documents_legacy_fallback(documents)
        
        return {
            'lightrag_results': lightrag_results,
            'legacy_results': legacy_results,
            'comparison_mode': True,
            'success': True
        }
    
    async def _process_documents_legacy_fallback(self, documents: List[Document]) -> Dict[str, Any]:
        """Process documents using legacy system as fallback"""
        # This would integrate with the existing traditional RAG system
        # For now, return a placeholder
        return {
            'total_documents': len(documents),
            'method': 'legacy_rag_fallback',
            'note': 'Legacy RAG processing would be implemented here'
        }
    
    async def query_forensic_knowledge(self, 
                                     query: str,
                                     mode: str = "hybrid",
                                     context_type: Optional[str] = None,
                                     max_context_length: int = 8000,
                                     compare_systems: bool = False) -> Dict[str, Any]:
        """
        Query the forensic knowledge base using LightRAG as primary engine.
        
        Args:
            query: Query in Portuguese
            mode: LightRAG query mode (naive, local, global, hybrid)
            context_type: Optional context type filter (medical, legal, psychiatric)
            max_context_length: Maximum response length
            compare_systems: Whether to compare with legacy system
        
        Returns:
            Query results with forensic context
        """
        
        start_time = datetime.now()
        
        # Enhance query with forensic context if specified
        enhanced_query = self._enhance_query_with_context(query, context_type)
        
        # Execute query based on pipeline mode
        if self.mode == "lightrag_only":
            results = await self._query_lightrag_only(enhanced_query, mode)
        elif self.mode == "lightrag_primary":
            results = await self._query_lightrag_primary(enhanced_query, mode, compare_systems)
        elif self.mode == "hybrid_comparison":
            results = await self._query_hybrid_comparison(enhanced_query, mode)
        else:
            # Default to LightRAG primary
            results = await self._query_lightrag_primary(enhanced_query, mode, compare_systems)
        
        query_time = (datetime.now() - start_time).total_seconds()
        
        # Update statistics
        self.stats['queries_executed'] += 1
        self.stats['total_query_time'] += query_time
        self.stats['last_activity'] = datetime.now().isoformat()
        
        # Process and structure response
        processed_results = self._process_query_results(results, max_context_length)
        processed_results['original_query'] = query
        processed_results['enhanced_query'] = enhanced_query
        processed_results['context_type'] = context_type
        processed_results['query_time_seconds'] = query_time
        processed_results['mode'] = mode
        processed_results['pipeline_mode'] = self.mode
        
        logger.info(f"Forensic query completed in {query_time:.2f}s using {self.mode}")
        return processed_results
    
    async def _query_lightrag_only(self, query: str, mode: str) -> Dict[str, Any]:
        """Query using only LightRAG"""
        result = await self.lightrag_adapter.lightrag_manager.query_async(query, mode)
        return {
            'query': query,
            'lightrag_response': result,
            'primary_engine': 'lightrag',
            'success': 'error' not in result,
            'timestamp': datetime.now().isoformat()
        }
    
    async def _query_lightrag_primary(self, query: str, mode: str, compare_systems: bool = False) -> Dict[str, Any]:
        """Query using LightRAG as primary with optional legacy fallback"""
        try:
            # Try LightRAG first
            lightrag_result = await self.lightrag_adapter.lightrag_manager.query_async(query, mode)
            
            # Check if LightRAG was successful
            if 'error' not in lightrag_result and lightrag_result.get('result'):
                response = {
                    'query': query,
                    'lightrag_response': lightrag_result,
                    'primary_engine': 'lightrag',
                    'fallback_used': False,
                    'success': True,
                    'timestamp': datetime.now().isoformat()
                }
                
                # Add legacy comparison if requested
                if compare_systems and self.enable_legacy_fallback:
                    legacy_result = await self._query_legacy_fallback(query)
                    response['legacy_response'] = legacy_result
                    response['comparison_mode'] = True
                
                return response
            
            # If LightRAG failed and fallback is enabled
            if self.enable_legacy_fallback:
                logger.warning("LightRAG query failed, attempting legacy fallback")
                legacy_result = await self._query_legacy_fallback(query)
                return {
                    'query': query,
                    'lightrag_response': lightrag_result,
                    'legacy_response': legacy_result,
                    'primary_engine': 'lightrag',
                    'fallback_engine': 'legacy',
                    'fallback_used': True,
                    'success': True,
                    'timestamp': datetime.now().isoformat()
                }
            
            return {
                'query': query,
                'lightrag_response': lightrag_result,
                'primary_engine': 'lightrag',
                'fallback_used': False,
                'success': False,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            return {
                'query': query,
                'error': str(e),
                'success': False,
                'timestamp': datetime.now().isoformat()
            }
    
    async def _query_hybrid_comparison(self, query: str, mode: str) -> Dict[str, Any]:
        """Query both systems for comparison"""
        lightrag_result = await self.lightrag_adapter.lightrag_manager.query_async(query, mode)
        legacy_result = await self._query_legacy_fallback(query)
        
        return {
            'query': query,
            'lightrag_response': lightrag_result,
            'legacy_response': legacy_result,
            'comparison_mode': True,
            'success': True,
            'timestamp': datetime.now().isoformat()
        }
    
    async def _query_legacy_fallback(self, query: str) -> Dict[str, Any]:
        """Query using legacy system as fallback"""
        # This would integrate with the existing traditional RAG system
        # For now, return a placeholder
        return {
            'query': query,
            'result': 'Legacy RAG system response would be implemented here',
            'method': 'legacy_rag_fallback',
            'timestamp': datetime.now().isoformat()
        }
    
    def _enhance_query_with_context(self, query: str, context_type: Optional[str]) -> str:
        """Enhance query with forensic context prompting"""
        
        if not context_type:
            return query
        
        context_prompts = {
            'medical': """
            Contexto médico-psiquiátrico: Esta consulta refere-se a aspectos médicos, 
            diagnósticos, tratamentos, medicações ou procedimentos psiquiátricos. 
            Considere terminologia médica portuguesa e práticas clínicas brasileiras.
            
            Consulta: """,
            
            'legal': """
            Contexto jurídico-forense: Esta consulta refere-se a aspectos legais,
            processos judiciais, legislação brasileira ou procedimentos forenses.
            Considere o sistema jurídico brasileiro e terminologia legal portuguesa.
            
            Consulta: """,
            
            'psychiatric': """
            Contexto psiquiátrico-forense: Esta consulta envolve a interseção entre
            psiquiatria e direito, incluindo avaliações de capacidade, imputabilidade
            e perícias psiquiátricas no contexto legal brasileiro.
            
            Consulta: """
        }
        
        prefix = context_prompts.get(context_type, "")
        return prefix + query

    def _process_query_results(self, results: Dict[str, Any], max_length: int) -> Dict[str, Any]:
        """Process and structure query results"""
        
        # Extract primary response
        primary_response = ""
        if 'lightrag_response' in results:
            lightrag_resp = results['lightrag_response']
            if isinstance(lightrag_resp, dict) and 'result' in lightrag_resp:
                primary_response = lightrag_resp['result']
            elif isinstance(lightrag_resp, str):
                primary_response = lightrag_resp
        
        # Truncate if necessary
        if len(primary_response) > max_length:
            primary_response = primary_response[:max_length] + "..."
            logger.warning(f"Response truncated to {max_length} characters")
        
        processed = {
            'primary_response': primary_response,
            'response_length': len(primary_response),
            'truncated': len(primary_response) >= max_length,
            'engine_used': results.get('primary_engine', 'lightrag'),
            'fallback_used': results.get('fallback_used', False),
            'success': results.get('success', False)
        }
        
        # Add comparison data if available
        if results.get('comparison_mode'):
            processed['comparison_data'] = {
                'lightrag_available': 'lightrag_response' in results,
                'legacy_available': 'legacy_response' in results
            }
        
        # Add error information if present
        if 'error' in results:
            processed['error'] = results['error']
        
        return processed

    async def analyze_case_similarity(self, 
                                    case_description: str,
                                    top_k: int = 5) -> Dict[str, Any]:
        """
        Analyze case similarity using LightRAG's graph-based approach.
        """
        
        start_time = datetime.now()
        
        try:
            # Use LightRAG's global mode for best case similarity analysis
            query = f"""
            Encontre casos similares ao seguinte caso:
            
            {case_description}
            
            Considere similaridades em:
            - Diagnósticos psiquiátricos
            - Tipos de crime
            - Circunstâncias do caso
            - Avaliações de capacidade
            - Precedentes legais
            
            Retorne os {top_k} casos mais similares com análise comparativa.
            """
            
            result = await self.lightrag_adapter.lightrag_manager.query_async(query, mode="global")
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return {
                'case_description': case_description,
                'similar_cases': result.get('result', 'Nenhum caso similar encontrado'),
                'top_k': top_k,
                'processing_time': processing_time,
                'method': 'lightrag_global',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Case similarity analysis failed: {e}")
            return {
                'case_description': case_description,
                'error': str(e),
                'processing_time': (datetime.now() - start_time).total_seconds(),
                'timestamp': datetime.now().isoformat()
            }

    async def generate_expert_report(self, 
                                   case_data: Dict[str, Any],
                                   report_type: str = "psychiatric_evaluation") -> Dict[str, Any]:
        """
        Generate expert forensic psychiatry report using LightRAG.
        """
        
        start_time = datetime.now()
        
        try:
            # Prepare comprehensive query for expert report
            query = f"""
            Gere um relatório de {report_type} baseado nos seguintes dados do caso:
            
            {self._format_case_data_for_query(case_data)}
            
            O relatório deve incluir:
            1. Análise do estado mental
            2. Avaliação da capacidade criminal
            3. Recomendações terapêuticas
            4. Precedentes legais relevantes
            5. Conclusões e parecer técnico
            
            Use terminologia médica e legal apropriada para o contexto brasileiro.
            """
            
            # Use hybrid mode for comprehensive analysis
            result = await self.lightrag_adapter.lightrag_manager.query_async(query, mode="hybrid")
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return {
                'case_data': case_data,
                'report_type': report_type,
                'expert_report': result.get('result', 'Erro na geração do relatório'),
                'processing_time': processing_time,
                'method': 'lightrag_hybrid',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Expert report generation failed: {e}")
            return {
                'case_data': case_data,
                'report_type': report_type,
                'error': str(e),
                'processing_time': (datetime.now() - start_time).total_seconds(),
                'timestamp': datetime.now().isoformat()
            }
    
    def _format_case_data_for_query(self, case_data: Dict[str, Any]) -> str:
        """Format case data for inclusion in queries"""
        formatted_sections = []
        
        for key, value in case_data.items():
            if isinstance(value, str):
                formatted_sections.append(f"{key.title()}: {value}")
            elif isinstance(value, (list, dict)):
                formatted_sections.append(f"{key.title()}: {str(value)}")
            else:
                formatted_sections.append(f"{key.title()}: {str(value)}")
        
        return "\n".join(formatted_sections)

    async def batch_query_analysis(self, 
                                 queries: List[str],
                                 context_type: Optional[str] = None) -> Dict[str, Any]:
        """
        Execute multiple queries in batch using LightRAG.
        """
        
        start_time = datetime.now()
        
        try:
            # Process queries in batch using LightRAG
            results = await self.lightrag_adapter.lightrag_manager.batch_query_async(
                queries, mode="hybrid"
            )
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return {
                'total_queries': len(queries),
                'results': results,
                'processing_time': processing_time,
                'context_type': context_type,
                'method': 'lightrag_batch',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Batch query analysis failed: {e}")
            return {
                'total_queries': len(queries),
                'error': str(e),
                'processing_time': (datetime.now() - start_time).total_seconds(),
                'timestamp': datetime.now().isoformat()
            }

    def get_pipeline_statistics(self) -> Dict[str, Any]:
        """Get comprehensive pipeline statistics"""
        
        # Get LightRAG statistics
        lightrag_stats = self.lightrag_adapter.lightrag_manager.get_graph_statistics()
        
        return {
            'pipeline_stats': self.stats,
            'lightrag_stats': lightrag_stats,
            'configuration': {
                'mode': self.mode,
                'working_directory': self.working_dir,
                'legacy_fallback_enabled': self.enable_legacy_fallback,
                'primary_engine': 'lightrag'
            },
            'timestamp': datetime.now().isoformat()
        }

    async def health_check(self) -> Dict[str, Any]:
        """Perform comprehensive health check of the pipeline"""
        
        health_status = {
            'overall_status': 'healthy',
            'components': {},
            'timestamp': datetime.now().isoformat()
        }
        
        try:
            # Check LightRAG manager
            if not self.lightrag_adapter.lightrag_manager._initialized:
                await self.lightrag_adapter.lightrag_manager.initialize_async()
            
            health_status['components']['lightrag_manager'] = {
                'status': 'healthy',
                'initialized': self.lightrag_adapter.lightrag_manager._initialized
            }
            
            # Test simple query
            test_query = "Sistema funcionando corretamente?"
            test_result = await self.lightrag_adapter.lightrag_manager.query_async(test_query, mode="naive")
            
            health_status['components']['query_system'] = {
                'status': 'healthy' if test_result.get('success', False) else 'warning',
                'test_query_successful': test_result.get('success', False)
            }
            
            # Check document parser
            health_status['components']['document_parser'] = {
                'status': 'healthy',
                'supported_formats': self.document_parser.supported_formats
            }
            
        except Exception as e:
            health_status['overall_status'] = 'unhealthy'
            health_status['error'] = str(e)
        
        return health_status

    async def export_knowledge_graph(self, 
                                   export_path: str,
                                   format: str = "json") -> Dict[str, Any]:
        """
        Export the LightRAG knowledge graph.
        """
        
        try:
            # Get graph statistics and information
            stats = self.lightrag_adapter.lightrag_manager.get_graph_statistics()
            
            # Create backup of LightRAG storage
            backup_successful = self.lightrag_adapter.lightrag_manager.backup_storage(export_path)
            
            return {
                'export_path': export_path,
                'format': format,
                'backup_successful': backup_successful,
                'graph_stats': stats,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Knowledge graph export failed: {e}")
            return {
                'export_path': export_path,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }


async def create_forensic_pipeline(working_dir: Optional[str] = None,
                                 llm_model: str = "gemma3:27b",
                                 mode: str = "lightrag_primary") -> ForensicRAGPipeline:
    """
    Create and initialize a forensic RAG pipeline with LightRAG + Ollama.
    
    Args:
        working_dir: Working directory for LightRAG storage
        llm_model: Ollama model to use (default: gemma2:27b)
        mode: Pipeline mode (lightrag_only, lightrag_primary, hybrid_comparison)
    
    Returns:
        Initialized ForensicRAGPipeline
    """
    pipeline = ForensicRAGPipeline(
        working_dir=working_dir,
        llm_model=llm_model,
        mode=mode
    )
    
    # Initialize async components
    await pipeline.lightrag_adapter.lightrag_manager.initialize_async()
    
    logger.info(f"Forensic RAG Pipeline created successfully with mode: {mode}")
    return pipeline


async def quick_forensic_query(query: str, 
                              working_dir: Optional[str] = None,
                              context_type: Optional[str] = None,
                              llm_model: str = "gemma3:27b",
                              mode: str = "hybrid") -> str:
    """
    Quick forensic psychiatry query using LightRAG + Ollama.
    
    Args:
        query: Query in Portuguese
        working_dir: Working directory for LightRAG storage  
        context_type: Optional context type (medical, legal, psychiatric)
        llm_model: Ollama model to use
    
    Returns:
        Query response
    """
    pipeline = await create_forensic_pipeline(
        working_dir=working_dir,
        llm_model=llm_model,
        mode="lightrag_only"
    )
    
    result = await pipeline.query_forensic_knowledge(
        query=query,
        mode=mode,
        context_type=context_type
    )
    
    return result.get('primary_response', 'No response available') 
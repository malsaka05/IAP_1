"""
LightRAG Manager for Forensic Psychiatry RAG System
Manages LightRAG integration with Brazilian Portuguese medical/legal documents
Uses Ollama for completely local operation with Gemma3:27B
"""

import os
import asyncio
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
from loguru import logger
from datetime import datetime

try:
    from lightrag import LightRAG, QueryParam
    from lightrag.llm import ollama_model_complete, ollama_embed
    from lightrag.utils import EmbeddingDim
    from lightrag.base import BaseKVStorage
    LIGHTRAG_AVAILABLE = True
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
from ..embeddings.embedding_generator import EmbeddingGenerator


class LightRAGManager:
    """
    Manages LightRAG integration for forensic psychiatry documents.
    Provides advanced graph-based RAG capabilities with Portuguese language support.
    Uses Ollama for completely local operation.
    """
    
    def __init__(self, working_dir: Optional[str] = None, llm_model: str = "gemma2:27b"):
        if not LIGHTRAG_AVAILABLE:
            raise ImportError("LightRAG is required. Install with: pip install lightrag")
        
        self.config = get_lightrag_config()
        self.embedding_config = get_embedding_config()
        
        # Set up working directory
        self.working_dir = working_dir or self.config.get('working_dir', './data/lightrag')
        Path(self.working_dir).mkdir(parents=True, exist_ok=True)
        
        # Ollama configuration
        self.ollama_host = self.config.get('llm', {}).get('host', 'http://localhost:11434')
        self.llm_model = llm_model
        self.embedding_model = self.config.get('embedding', {}).get('model', 'nomic-embed-text')
        
        # Initialize LightRAG with Portuguese-optimized settings
        self.rag = self._initialize_lightrag_ollama()
        self._initialized = False
        
        # Integration with our existing components
        self.embedding_generator = EmbeddingGenerator()
        
        logger.info(f"LightRAG Manager initialized with Ollama - Model: {self.llm_model}")
        logger.info(f"Working directory: {self.working_dir}")
    
    def _initialize_lightrag_ollama(self) -> LightRAG:
        """Initialize LightRAG with Ollama for completely local operation"""
        
        # Portuguese-specific prompts for better entity extraction
        entity_extract_prompt = """
        -Informações Meta-
        Abaixo está uma instrução que descreve uma tarefa para analisar documentos médicos e jurídicos em português brasileiro.
        
        -Dados Reais-
        Você é um especialista mundial em medicina forense e direito brasileiro, especializado em psiquiatria forense.
        Você precisa extrair entidades do seguinte texto em português. Essas entidades podem incluir:
        - PESSOA (Pessoas): pacientes, médicos, advogados, juízes, réus, testemunhas
        - CONDIÇÃO (Condições médicas): transtornos mentais, diagnósticos, sintomas
        - MEDICAÇÃO (Medicamentos): medicamentos, dosagens, tratamentos
        - CRIME (Crimes): tipos de crime, artigos do código penal
        - INSTITUIÇÃO (Instituições): hospitais, tribunais, delegacias
        - PROCEDIMENTO (Procedimentos legais/médicos): perícias, consultas, audiências
        
        Extraia entidades em português, mantendo a terminologia original.
        
        Formato de Extração de Entidades:
        (nome_entidade<|>tipo_entidade<|>descrição_entidade)
        
        Texto: {input_text}
        """
        
        relation_extract_prompt = """
        -Informações Meta-
        Abaixo está uma instrução para analisar relacionamentos em documentos de psiquiatria forense brasileira.
        
        -Dados Reais-
        Você é um especialista em psiquiatria forense e medicina legal brasileira.
        Dadas as entidades, analise os relacionamentos entre elas no contexto de:
        - Relacionamentos paciente-médico
        - Relacionamentos crime-vítima
        - Relacionamentos diagnóstico-tratamento
        - Relacionamentos de procedimentos legais
        
        Gere relacionamentos em português usando terminologia médica e legal apropriada.
        
        Formato de Relacionamento:
        (entidade_origem<|>relacionamento<|>entidade_destino<|>descrição_relacionamento)
        
        Entidades: {input_text}
        """
        
        # Configure Ollama LLM function
        def ollama_llm_func(prompt: str, **kwargs) -> str:
            """Local Ollama LLM function for LightRAG"""
            return asyncio.run(ollama_model_complete(
                prompt=prompt,
                model=self.llm_model,
                host=self.ollama_host,
                **kwargs
            ))
        
        # Configure Ollama embedding function  
        def ollama_embed_func(texts: list[str]) -> list[list[float]]:
            """Local Ollama embedding function for LightRAG"""
            return asyncio.run(ollama_embed(
                texts=texts,
                embed_model=self.embedding_model,
                host=self.ollama_host
            ))
        
        # Initialize LightRAG with Ollama
        rag = LightRAG(
            working_dir=self.working_dir,
            llm_model_func=ollama_llm_func,
            embed_func=EmbeddingDim(
                embedding_dim=self.config.get('embedding', {}).get('dimension', 768),
                func=ollama_embed_func
            ),
            entity_extract_prompt=entity_extract_prompt,
            relation_extract_prompt=relation_extract_prompt,
            # Optimize for Portuguese text
            chunk_token_size=self.config.get('graph', {}).get('chunk_token_size', 1200),
            chunk_overlap_token_size=self.config.get('graph', {}).get('chunk_overlap_token_size', 100),
            max_async=self.config.get('graph', {}).get('max_async', 4),
            max_tokens=self.config.get('llm', {}).get('max_tokens', 32768),
            enable_llm_cache=self.config.get('graph', {}).get('enable_llm_cache', True)
        )
        
        return rag
    
    async def initialize_async(self):
        """Initialize async components of LightRAG"""
        if not self._initialized:
            try:
                # Check Ollama connectivity
                await self._verify_ollama_connection()
                
                # Initialize LightRAG storages
                await self.rag.initialize_storages()
                
                self._initialized = True
                logger.info("LightRAG async initialization completed with Ollama")
            except Exception as e:
                logger.error(f"Failed to initialize LightRAG async components: {e}")
                raise
    
    async def _verify_ollama_connection(self):
        """Verify Ollama is running and models are available"""
        try:
            import httpx
            
            # Check if Ollama is running
            async with httpx.AsyncClient() as client:
                response = await client.get(f"{self.ollama_host}/api/tags")
                if response.status_code == 200:
                    models = response.json().get('models', [])
                    model_names = [model['name'] for model in models]
                    
                    # Check if required models are available
                    if self.llm_model not in model_names:
                        logger.warning(f"LLM model {self.llm_model} not found in Ollama. Available: {model_names}")
                        logger.info(f"To install: ollama pull {self.llm_model}")
                    
                    if self.embedding_model not in model_names:
                        logger.warning(f"Embedding model {self.embedding_model} not found in Ollama. Available: {model_names}")
                        logger.info(f"To install: ollama pull {self.embedding_model}")
                    
                    logger.info(f"Ollama connection verified. Available models: {len(model_names)}")
                else:
                    raise Exception(f"Ollama not responding: {response.status_code}")
                    
        except Exception as e:
            logger.error(f"Failed to verify Ollama connection: {e}")
            logger.info("Make sure Ollama is running: ollama serve")
            raise
    
    async def insert_documents_async(self, documents: List[Document]) -> Dict[str, Any]:
        """Insert documents into LightRAG asynchronously"""
        if not self._initialized:
            await self.initialize_async()
        
        results = {
            'total_documents': len(documents),
            'successful_insertions': 0,
            'failed_insertions': 0,
            'errors': []
        }
        
        for doc in documents:
            try:
                # Prepare document content with metadata
                content = self._prepare_document_content(doc)
                
                # Insert into LightRAG
                await self.rag.ainsert(content)
                
                results['successful_insertions'] += 1
                logger.info(f"Successfully inserted document: {doc.id}")
                
            except Exception as e:
                results['failed_insertions'] += 1
                results['errors'].append(f"Document {doc.id}: {str(e)}")
                logger.error(f"Failed to insert document {doc.id}: {e}")
        
        logger.info(f"Document insertion completed: {results['successful_insertions']}/{results['total_documents']} successful")
        return results
    
    def insert_documents_sync(self, documents: List[Document]) -> Dict[str, Any]:
        """Insert documents into LightRAG synchronously"""
        return asyncio.run(self.insert_documents_async(documents))
    
    def _prepare_document_content(self, doc: Document) -> str:
        """Prepare document content with metadata for LightRAG"""
        
        # Create structured content with metadata
        metadata_section = f"""
TIPO DE DOCUMENTO: {doc.document_type.value}
FONTE: {doc.source}
DATA: {doc.date.strftime('%d/%m/%Y') if hasattr(doc.date, 'strftime') else str(doc.date)}
ID: {doc.id}

---CONTEÚDO---
"""
        
        return metadata_section + doc.content
    
    async def query_async(self, query: str, mode: str = "hybrid") -> Dict[str, Any]:
        """Query LightRAG asynchronously with different modes"""
        if not self._initialized:
            await self.initialize_async()
        
        start_time = datetime.now()
        
        try:
            # Execute query with specified mode
            result = await self.rag.aquery(query, param=QueryParam(mode=mode))
            
            query_time = (datetime.now() - start_time).total_seconds()
            
            return {
                'query': query,
                'mode': mode,
                'result': result,
                'processing_time': query_time,
                'timestamp': datetime.now().isoformat(),
                'model_used': self.llm_model,
                'embedding_model': self.embedding_model
            }
            
        except Exception as e:
            logger.error(f"LightRAG query failed: {e}")
            return {
                'query': query,
                'mode': mode,
                'result': None,
                'error': str(e),
                'processing_time': (datetime.now() - start_time).total_seconds(),
                'timestamp': datetime.now().isoformat()
            }

    def query_sync(self, query: str, mode: str = "hybrid") -> Dict[str, Any]:
        """Query LightRAG synchronously"""
        return asyncio.run(self.query_async(query, mode))
    
    async def batch_query_async(self, queries: List[str], mode: str = "hybrid") -> List[Dict[str, Any]]:
        """Execute multiple queries asynchronously"""
        if not self._initialized:
            await self.initialize_async()
        
        tasks = []
        for query in queries:
            task = self.query_async(query, mode)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results and handle exceptions
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({
                    'query': queries[i],
                    'mode': mode,
                    'result': None,
                    'error': str(result),
                    'timestamp': datetime.now().isoformat()
                })
            else:
                processed_results.append(result)
        
        return processed_results
    
    def get_forensic_context_for_rag(self, query: str, max_context_length: int = 8000) -> Dict[str, Any]:
        """Get forensic-specific context for RAG queries"""
        
        # Portuguese forensic psychiatry context keywords
        forensic_keywords = {
            'legal': ['crime', 'processo', 'sentença', 'acusação', 'defesa', 'tribunal', 'juiz', 'advogado'],
            'medical': ['diagnóstico', 'tratamento', 'medicação', 'sintoma', 'psiquiatra', 'consulta'],
            'psychiatric': ['transtorno', 'doença mental', 'capacidade', 'imputabilidade', 'perícia']
        }
        
        # Analyze query for context
        query_lower = query.lower()
        detected_contexts = []
        
        for context_type, keywords in forensic_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                detected_contexts.append(context_type)
        
        return {
            'detected_contexts': detected_contexts,
            'forensic_keywords': forensic_keywords,
            'enhanced_query': query,
            'context_length': max_context_length
        }
    
    def compare_rag_modes(self, query: str) -> Dict[str, Any]:
        """Compare different LightRAG query modes"""
        
        modes = ['naive', 'local', 'global', 'hybrid']
        results = {}
        
        for mode in modes:
            try:
                start_time = datetime.now()
                result = self.query_sync(query, mode)
                end_time = datetime.now()
                
                results[mode] = {
                    'result': result['result'],
                    'processing_time': (end_time - start_time).total_seconds(),
                    'success': True
                }
            except Exception as e:
                results[mode] = {
                    'result': None,
                    'error': str(e),
                    'processing_time': 0,
                    'success': False
                }
        
        return {
            'query': query,
            'mode_comparison': results,
            'timestamp': datetime.now().isoformat()
        }
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """Get statistics about the knowledge graph"""
        try:
            # Get basic storage information
            storage_path = Path(self.working_dir)
            storage_size = sum(f.stat().st_size for f in storage_path.rglob('*') if f.is_file())
            
            return {
                'working_directory': str(self.working_dir),
                'storage_size_bytes': storage_size,
                'storage_size_mb': round(storage_size / (1024 * 1024), 2),
                'llm_model': self.llm_model,
                'embedding_model': self.embedding_model,
                'ollama_host': self.ollama_host,
                'initialized': self._initialized,
                'timestamp': datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error getting graph statistics: {e}")
            return {
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def clear_storage(self) -> bool:
        """Clear LightRAG storage"""
        try:
            import shutil
            
            if Path(self.working_dir).exists():
                shutil.rmtree(self.working_dir)
                logger.info(f"Cleared LightRAG storage: {self.working_dir}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error clearing storage: {e}")
            return False
    
    def backup_storage(self, backup_path: str) -> bool:
        """Backup LightRAG storage"""
        try:
            import shutil
            
            source = Path(self.working_dir)
            destination = Path(backup_path)
            
            if source.exists():
                shutil.copytree(source, destination, dirs_exist_ok=True)
                logger.info(f"Backed up LightRAG storage from {source} to {destination}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error backing up storage: {e}")
            return False


def get_lightrag_config() -> Dict[str, Any]:
    """Get LightRAG configuration from config file"""
    from ..utils.config import load_config
    
    try:
        config = load_config()
        return config.get('lightrag', {})
    except Exception as e:
        logger.warning(f"Could not load LightRAG config: {e}")
        return {
            'working_dir': './data/lightrag',
            'llm': {'model': 'gemma2:27b', 'host': 'http://localhost:11434'},
            'embedding': {'model': 'nomic-embed-text', 'host': 'http://localhost:11434'}
        }


def create_lightrag_manager(working_dir: Optional[str] = None, llm_model: str = "gemma2:27b") -> LightRAGManager:
    """Create a LightRAG manager instance"""
    return LightRAGManager(working_dir, llm_model)


async def quick_rag_query(query: str, working_dir: Optional[str] = None) -> str:
    """Quick RAG query using LightRAG with Ollama"""
    manager = create_lightrag_manager(working_dir)
    result = await manager.query_async(query)
    return result.get('result', 'No result available') 
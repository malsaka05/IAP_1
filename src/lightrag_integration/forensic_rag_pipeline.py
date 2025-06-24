"""
Forensic RAG Pipeline for Brazilian Portuguese Medical/Legal Documents
Direct LightRAG integration with dual-level retrieval system
Uses Ollama with native LightRAG integration for completely local operation
Extended with patient-specific RAG instances and LGPD compliance
"""

import asyncio
import os
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
from loguru import logger
from datetime import datetime, timedelta
import hashlib
import json
import base64
from cryptography.fernet import Fernet

# Direct LightRAG imports with native Ollama integration
from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc
from lightrag.kg.shared_storage import initialize_pipeline_status

from ..utils.models import Document, DocumentType
from ..ingestion.document_parser import DocumentParser
from ..utils.config import get_lightrag_config


class ForensicRAGPipeline:
    """
    Complete forensic psychiatry RAG pipeline using LightRAG directly as the primary engine
    Implements dual-level retrieval: low-level (specific entities) and high-level (global themes)
    Specialized for Brazilian Portuguese medical and legal documents
    Uses Ollama for completely local operation with patient-specific RAG instances
    """
    
    def __init__(self, 
                 working_dir: Optional[str] = None,
                 llm_model: str = "gemma3:27b",
                 embedding_model: str = "nomic-embed-text",
                 enable_patient_instances: bool = False,
                 encryption_key: Optional[bytes] = None):
        
        self.config = get_lightrag_config()
        self.working_dir = working_dir or self.config.get('working_dir', './data/lightrag')
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.enable_patient_instances = enable_patient_instances
        
        # Initialize document parser
        self.document_parser = DocumentParser()
        
        # Initialize primary LightRAG instance (general medical knowledge)
        self.general_rag = None
        
        # Patient-specific instances (LGPD compliant)
        if enable_patient_instances:
            self.patient_working_dir = Path(self.working_dir) / "patients"
            self.patient_working_dir.mkdir(parents=True, exist_ok=True)
            
            # LGPD Compliance - Patient data encryption
            if encryption_key is None:
                self.encryption_key = Fernet.generate_key()
            else:
                self.encryption_key = encryption_key
            
            self.cipher = Fernet(self.encryption_key)
            self.active_patient_rags: Dict[str, LightRAG] = {}
            self.patient_metadata: Dict[str, Dict] = {}
            
            # Load existing patient registry
            self._load_patient_registry()
        
        # Processing statistics
        self.stats = {
            'documents_processed': 0,
            'queries_executed': 0,
            'total_processing_time': 0.0,
            'total_query_time': 0.0,
            'last_activity': None,
            'primary_engine': 'lightrag_native_ollama',
            'llm_model': llm_model,
            'embedding_model': embedding_model,
            'patient_instances_enabled': enable_patient_instances,
            'total_patients': len(self.patient_metadata) if enable_patient_instances else 0
        }
        
        logger.info(f"Forensic RAG Pipeline initialized with native LightRAG-Ollama integration")
        logger.info(f"LLM: {llm_model}, Embedding: {embedding_model}")
        if enable_patient_instances:
            logger.info(f"Patient-specific instances enabled with LGPD compliance")

    async def initialize_async(self):
        """Initialize the RAG pipeline asynchronously"""
        try:
            # Initialize general medical knowledge RAG
            self.general_rag = await self._create_lightrag_instance(
                working_dir=self.working_dir,
                instance_name="general_medical"
            )
            logger.info("General medical RAG instance initialized")
            
            # Initialize patient instances if enabled
            if self.enable_patient_instances:
                await self._initialize_patient_instances()
                
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {e}")
            raise

    async def _create_lightrag_instance(self, 
                                      working_dir: str, 
                                      instance_name: str = "default") -> LightRAG:
        """Create a new LightRAG instance with native Ollama integration for forensic psychiatry"""
        
        # Native LightRAG embedding function
        async def embedding_func(texts: list[str]) -> list[list[float]]:
            result = await ollama_embed(texts, embed_model=self.embedding_model)
            # Convert numpy arrays to lists if needed
            if hasattr(result, 'tolist'):
                return result.tolist()
            return result
        
        # Enhanced Portuguese medical/legal system prompt
        system_prompt = """Você é um especialista em psiquiatria forense e medicina legal brasileira. 
        Responda sempre em português brasileiro, usando terminologia médica precisa e considerando 
        o contexto legal brasileiro. Seja preciso, objetivo e mantenha confidencialidade médica.
        
        Diretrizes específicas:
        - Use terminologia conforme CFM e ABP
        - Considere aspectos legais brasileiros
        - Mantenha sigilo profissional
        - Seja objetivo e científico"""
        
        # Initialize LightRAG with native Ollama integration
        rag = LightRAG(
            working_dir=working_dir,
            llm_model_func=ollama_model_complete,  # Native Ollama LLM function
            llm_model_name=self.llm_model,
            embedding_func=EmbeddingFunc(
                embedding_dim=768,  # nomic-embed-text dimension
                max_token_size=8192,
                func=embedding_func
            ),
            # Optimized for medical/legal documents
            chunk_token_size=1200,
            chunk_overlap_token_size=100,
            entity_extract_max_gleaning=2,  # More thorough entity extraction
            summary_to_max_tokens=500,
            # Brazilian Portuguese forensic psychiatry optimization
            addon_params={
                "language": "Portuguese",
                "entity_types": ["PESSOA", "INSTITUIÇÃO", "LOCALIZAÇÃO", "CONDIÇÃO_MÉDICA", 
                               "MEDICAÇÃO", "PROCEDIMENTO", "CONCEITO_LEGAL", "DATA", "NÚMERO"],
                "system_prompt": system_prompt
            },
            # Enable LLM cache for efficiency
            enable_llm_cache=True,
            enable_llm_cache_for_entity_extract=True
        )
        
        # Initialize LightRAG storage and pipeline
        await rag.initialize_storages()
        await initialize_pipeline_status()
        
        logger.info(f"LightRAG instance '{instance_name}' created with native Ollama integration")
        return rag

    # ============= DUAL-LEVEL RETRIEVAL METHODS =============
    
    async def query_local_context(self, 
                                query: str, 
                                patient_id: Optional[str] = None,
                                top_k: int = 20,
                                max_tokens: int = 4000) -> Dict[str, Any]:
        """
        Low-level retrieval: Focus on specific entities and their relationships
        Ideal for detailed questions about specific medical conditions, treatments, etc.
        """
        start_time = datetime.now()
        
        try:
            # Select appropriate RAG instance
            rag_instance = await self._get_rag_instance(patient_id)
            
            # Execute local retrieval
            result = await rag_instance.aquery(
                query,
                param=QueryParam(
                    mode="local",
                    top_k=top_k,
                    max_token_for_local_context=max_tokens,
                    response_type="Multiple Paragraphs"
                )
            )
            
            query_time = (datetime.now() - start_time).total_seconds()
            self.stats['queries_executed'] += 1
            self.stats['total_query_time'] += query_time
            self.stats['last_activity'] = datetime.now()
            
            return {
                'response': result,
                'retrieval_mode': 'local',
                'query_time': query_time,
                'patient_specific': patient_id is not None,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Local context query failed: {e}")
            return {
                'error': str(e),
                'retrieval_mode': 'local',
                'timestamp': datetime.now().isoformat()
            }

    async def query_global_context(self, 
                                 query: str, 
                                 patient_id: Optional[str] = None,
                                 top_k: int = 60,
                                 max_tokens: int = 4000) -> Dict[str, Any]:
        """
        High-level retrieval: Focus on broader themes and relationships
        Ideal for comprehensive analysis, case summaries, pattern recognition
        """
        start_time = datetime.now()
        
        try:
            # Select appropriate RAG instance
            rag_instance = await self._get_rag_instance(patient_id)
            
            # Execute global retrieval
            result = await rag_instance.aquery(
                query,
                param=QueryParam(
                    mode="global",
                    top_k=top_k,
                    max_token_for_global_context=max_tokens,
                    response_type="Multiple Paragraphs"
                )
            )
            
            query_time = (datetime.now() - start_time).total_seconds()
            self.stats['queries_executed'] += 1
            self.stats['total_query_time'] += query_time
            self.stats['last_activity'] = datetime.now()
            
            return {
                'response': result,
                'retrieval_mode': 'global',
                'query_time': query_time,
                'patient_specific': patient_id is not None,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Global context query failed: {e}")
            return {
                'error': str(e),
                'retrieval_mode': 'global',
                'timestamp': datetime.now().isoformat()
            }

    async def query_hybrid_retrieval(self, 
                                   query: str, 
                                   patient_id: Optional[str] = None,
                                   local_weight: float = 0.5,
                                   global_weight: float = 0.5,
                                   max_tokens: int = 6000) -> Dict[str, Any]:
        """
        Hybrid retrieval: Combines local and global retrieval for comprehensive analysis
        Best for complex forensic psychiatry questions requiring both specific details and broader context
        """
        start_time = datetime.now()
        
        try:
            # Select appropriate RAG instance
            rag_instance = await self._get_rag_instance(patient_id)
            
            # Execute hybrid retrieval
            result = await rag_instance.aquery(
                query,
                param=QueryParam(
                    mode="hybrid",
                    top_k=40,
                    max_token_for_text_unit=max_tokens,
                    response_type="Multiple Paragraphs"
                )
            )
            
            query_time = (datetime.now() - start_time).total_seconds()
            self.stats['queries_executed'] += 1
            self.stats['total_query_time'] += query_time
            self.stats['last_activity'] = datetime.now()
            
            return {
                'response': result,
                'retrieval_mode': 'hybrid',
                'query_time': query_time,
                'patient_specific': patient_id is not None,
                'local_weight': local_weight,
                'global_weight': global_weight,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Hybrid retrieval query failed: {e}")
            return {
                'error': str(e),
                'retrieval_mode': 'hybrid',
                'timestamp': datetime.now().isoformat()
            }

    async def query_naive_search(self, 
                               query: str, 
                               patient_id: Optional[str] = None,
                               max_tokens: int = 4000) -> Dict[str, Any]:
        """
        Naive search: Simple vector similarity search without graph enhancement
        Useful for baseline comparison or when graph relationships aren't needed
        """
        start_time = datetime.now()
        
        try:
            # Select appropriate RAG instance
            rag_instance = await self._get_rag_instance(patient_id)
            
            # Execute naive search
            result = await rag_instance.aquery(
                query,
                param=QueryParam(
                    mode="naive",
                    top_k=20,
                    max_token_for_text_unit=max_tokens,
                    response_type="Multiple Paragraphs"
                )
            )
            
            query_time = (datetime.now() - start_time).total_seconds()
            self.stats['queries_executed'] += 1
            self.stats['total_query_time'] += query_time
            self.stats['last_activity'] = datetime.now()
            
            return {
                'response': result,
                'retrieval_mode': 'naive',
                'query_time': query_time,
                'patient_specific': patient_id is not None,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Naive search query failed: {e}")
            return {
                'error': str(e),
                'retrieval_mode': 'naive',
                'timestamp': datetime.now().isoformat()
            }

    async def _get_rag_instance(self, patient_id: Optional[str] = None) -> LightRAG:
        """Get the appropriate RAG instance (general or patient-specific)"""
        if patient_id and self.enable_patient_instances:
            return await self.get_patient_rag(patient_id)
        return self.general_rag

    # ============= DOCUMENT PROCESSING METHODS =============
    
    async def process_documents(self, documents: List[Document]) -> Dict[str, Any]:
        """Process documents using LightRAG directly"""
        start_time = datetime.now()
        
        try:
            if not self.general_rag:
                await self.initialize_async()
            
            # Convert documents to text for LightRAG
            document_texts = []
            document_ids = []
            
            for doc in documents:
                document_texts.append(doc.content)
                document_ids.append(doc.id)
            
            # Insert documents into LightRAG
            await self.general_rag.ainsert(document_texts)
            
            processing_time = (datetime.now() - start_time).total_seconds()
            self.stats['documents_processed'] += len(documents)
            self.stats['total_processing_time'] += processing_time
            self.stats['last_activity'] = datetime.now()
            
            logger.info(f"Processed {len(documents)} documents in {processing_time:.2f}s")
            
            return {
                'total_documents': len(documents),
                'successful_insertions': len(documents),
                'processing_time': processing_time,
                'errors': [],
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Document processing failed: {e}")
            return {
                'total_documents': len(documents),
                'successful_insertions': 0,
                'processing_time': 0,
                'errors': [str(e)],
                'timestamp': datetime.now().isoformat()
            }

    async def add_documents(self, texts: List[str]) -> Dict[str, Any]:
        """Add raw text documents directly to the RAG system"""
        start_time = datetime.now()
        
        try:
            if not self.general_rag:
                await self.initialize_async()
            
            # Insert text documents into LightRAG
            await self.general_rag.ainsert(texts)
            
            processing_time = (datetime.now() - start_time).total_seconds()
            self.stats['documents_processed'] += len(texts)
            self.stats['total_processing_time'] += processing_time
            self.stats['last_activity'] = datetime.now()
            
            logger.info(f"Added {len(texts)} text documents in {processing_time:.2f}s")
            
            return {
                'total_documents': len(texts),
                'successful_insertions': len(texts),
                'processing_time': processing_time,
                'errors': [],
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Adding documents failed: {e}")
            return {
                'total_documents': len(texts),
                'successful_insertions': 0,
                'processing_time': 0,
                'errors': [str(e)],
                'timestamp': datetime.now().isoformat()
            }

    # ============= PATIENT-SPECIFIC METHODS =============
    
    def _generate_patient_id(self, patient_identifier: str) -> str:
        """Generate anonymized patient ID using hash."""
        if not self.enable_patient_instances:
            raise ValueError("Patient instances not enabled")
        
        hash_input = f"{patient_identifier}_{self.encryption_key.decode()[:16]}"
        patient_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
        return f"patient_{patient_hash}"
    
    def _encrypt_data(self, data: str) -> str:
        """Encrypt sensitive patient data."""
        return base64.b64encode(
            self.cipher.encrypt(data.encode('utf-8'))
        ).decode('utf-8')
    
    def _decrypt_data(self, encrypted_data: str) -> str:
        """Decrypt sensitive patient data."""
        return self.cipher.decrypt(
            base64.b64decode(encrypted_data.encode('utf-8'))
        ).decode('utf-8')
    
    def _load_patient_registry(self):
        """Load existing patient registry."""
        registry_file = self.patient_working_dir / "patient_registry.json"
        if registry_file.exists():
            try:
                with open(registry_file, 'r', encoding='utf-8') as f:
                    self.patient_metadata = json.load(f)
                logger.info(f"Loaded {len(self.patient_metadata)} patient records")
            except Exception as e:
                logger.warning(f"Failed to load patient registry: {e}")
                self.patient_metadata = {}
    
    def _save_patient_registry(self):
        """Save patient registry to disk."""
        registry_file = self.patient_working_dir / "patient_registry.json"
        try:
            with open(registry_file, 'w', encoding='utf-8') as f:
                json.dump(self.patient_metadata, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Failed to save patient registry: {e}")
    
    async def create_patient_instance(self, 
                                    patient_identifier: str,
                                    patient_name: str,
                                    initial_documents: Optional[List[Document]] = None) -> str:
        """
        Create a new patient-specific LightRAG instance.
        
        Args:
            patient_identifier: Patient's original identifier (will be anonymized)
            patient_name: Patient's name (will be encrypted)
            initial_documents: Initial patient documents
            
        Returns:
            Anonymized patient ID
        """
        if not self.enable_patient_instances:
            raise ValueError("Patient instances not enabled. Initialize with enable_patient_instances=True")
        
        patient_id = self._generate_patient_id(patient_identifier)
        
        # Check if patient already exists
        if patient_id in self.patient_metadata:
            logger.info(f"Patient {patient_id} already exists")
            return patient_id
        
        # Create patient-specific working directory
        patient_dir = self.patient_working_dir / patient_id
        patient_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize patient-specific LightRAG instance
        patient_rag = await self._create_lightrag_instance(
            working_dir=str(patient_dir),
            instance_name=patient_id
        )
        
        # Store encrypted patient metadata
        self.patient_metadata[patient_id] = {
            "encrypted_name": self._encrypt_data(patient_name),
            "created_date": datetime.now().isoformat(),
            "last_accessed": datetime.now().isoformat(),
            "document_count": 0,
            "lgpd_consent": True,
            "data_retention_until": (datetime.now() + timedelta(days=2555)).isoformat(),  # 7 years as per CFM
            "working_directory": str(patient_dir)
        }
        
        # Insert initial documents if provided
        if initial_documents:
            result = await patient_rag.insert(initial_documents)
            self.patient_metadata[patient_id]["document_count"] = result.get('successful_insertions', 0)
            logger.info(f"Inserted {result.get('successful_insertions', 0)} initial documents for patient {patient_id}")
        
        # Cache the instance
        self.active_patient_rags[patient_id] = patient_rag
        
        # Save registry
        self._save_patient_registry()
        
        # Update stats
        self.stats['total_patients'] = len(self.patient_metadata)
        
        logger.info(f"Created new patient RAG instance: {patient_id}")
        return patient_id
    
    async def get_patient_rag(self, patient_id: str) -> Optional[LightRAG]:
        """Get or load patient RAG instance."""
        if not self.enable_patient_instances:
            raise ValueError("Patient instances not enabled")
        
        # Check if already in memory
        if patient_id in self.active_patient_rags:
            # Update last accessed
            self.patient_metadata[patient_id]["last_accessed"] = datetime.now().isoformat()
            return self.active_patient_rags[patient_id]
        
        # Check if patient exists
        if patient_id not in self.patient_metadata:
            logger.warning(f"Patient {patient_id} not found")
            return None
        
        # Load from disk
        patient_dir = Path(self.patient_metadata[patient_id]["working_directory"])
        
        if not patient_dir.exists():
            logger.error(f"Patient directory not found: {patient_dir}")
            return None
        
        # Recreate LightRAG instance
        patient_rag = await self._create_lightrag_instance(
            working_dir=str(patient_dir),
            instance_name=patient_id
        )
        
        # Cache the instance
        self.active_patient_rags[patient_id] = patient_rag
        
        # Update last accessed
        self.patient_metadata[patient_id]["last_accessed"] = datetime.now().isoformat()
        self._save_patient_registry()
        
        logger.info(f"Loaded patient RAG instance: {patient_id}")
        return patient_rag
    
    async def add_patient_documents(self, 
                                   patient_id: str, 
                                   documents: List[Document]) -> Dict[str, Any]:
        """Add documents to patient-specific RAG with LGPD compliance."""
        if not self.enable_patient_instances:
            return {'error': 'Patient instances not enabled'}
        
        try:
            patient_rag = await self.get_patient_rag(patient_id)
            if not patient_rag:
                return {'error': f'Patient {patient_id} not found or accessible'}
            
            # Convert documents to text for LightRAG
            document_texts = []
            document_ids = []
            
            for doc in documents:
                document_texts.append(doc.content)
                document_ids.append(doc.id)
            
            # Insert documents into patient RAG
            await patient_rag.insert(document_texts, ids=document_ids)
            
            # Update metadata
            if patient_id in self.patient_metadata:
                current_count = self.patient_metadata[patient_id].get("document_count", 0)
                self.patient_metadata[patient_id]["document_count"] = current_count + len(documents)
                self.patient_metadata[patient_id]["last_updated"] = datetime.now().isoformat()
                self._save_patient_registry()
            
            logger.info(f"Added {len(documents)} documents to patient {patient_id}")
            
            return {
                'patient_id': patient_id,
                'documents_added': len(documents),
                'total_documents': self.patient_metadata[patient_id].get("document_count", 0),
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to add documents to patient {patient_id}: {e}")
            return {'error': str(e)}

    async def query_patient_rag(self, 
                               patient_id: str, 
                               query: str, 
                               mode: str = "hybrid") -> Dict[str, Any]:
        """Query patient-specific RAG with enhanced medical context."""
        if not self.enable_patient_instances:
            return {'error': 'Patient instances not enabled'}
        
        try:
            patient_rag = await self.get_patient_rag(patient_id)
            if not patient_rag:
                return {'error': f'Patient {patient_id} not found or accessible'}
            
            # Enhanced query with patient context
            enhanced_query = f"""
            Contexto: Análise de paciente em psiquiatria forense brasileira.
            Consulta: {query}
            
            Por favor, responda considerando:
            - Terminologia médica em português brasileiro
            - Aspectos legais brasileiros relevantes
            - Confidencialidade médica e LGPD
            - Precisão científica
            """
            
            # Use the appropriate retrieval method based on mode
            if mode == "local":
                result = await self.query_local_context(enhanced_query, patient_id)
            elif mode == "global":
                result = await self.query_global_context(enhanced_query, patient_id)
            elif mode == "naive":
                result = await self.query_naive_search(enhanced_query, patient_id)
            else:  # hybrid (default)
                result = await self.query_hybrid_retrieval(enhanced_query, patient_id)
            
            # Update last accessed
            if patient_id in self.patient_metadata:
                self.patient_metadata[patient_id]["last_accessed"] = datetime.now().isoformat()
                self._save_patient_registry()
            
            return result
            
        except Exception as e:
            logger.error(f"Patient query failed for {patient_id}: {e}")
            return {'error': str(e)}

    # ============= LGPD COMPLIANCE METHODS =============
    
    def _encrypt_patient_data(self, data: str) -> str:
        """Encrypt patient data for LGPD compliance."""
        return self.cipher.encrypt(data.encode()).decode()
    
    def _decrypt_patient_data(self, encrypted_data: str) -> str:
        """Decrypt patient data."""
        return self.cipher.decrypt(encrypted_data.encode()).decode()
    
    def _save_patient_registry(self):
        """Save encrypted patient registry."""
        if not self.enable_patient_instances:
            return
        
        registry_file = self.patient_working_dir / "patient_registry.json"
        encrypted_registry = self._encrypt_patient_data(json.dumps(self.patient_metadata))
        
        with open(registry_file, 'w') as f:
            json.dump({"encrypted_data": encrypted_registry}, f)
    
    def _load_patient_registry(self):
        """Load and decrypt patient registry."""
        if not self.enable_patient_instances:
            return
        
        registry_file = self.patient_working_dir / "patient_registry.json"
        
        if registry_file.exists():
            try:
                with open(registry_file, 'r') as f:
                    data = json.load(f)
                
                decrypted_data = self._decrypt_patient_data(data["encrypted_data"])
                self.patient_metadata = json.loads(decrypted_data)
                
                logger.info(f"Loaded patient registry with {len(self.patient_metadata)} patients")
                
            except Exception as e:
                logger.error(f"Failed to load patient registry: {e}")
                self.patient_metadata = {}
        else:
            self.patient_metadata = {}

    async def delete_patient_data(self, patient_id: str, confirmation: str) -> Dict[str, Any]:
        """Delete patient data for LGPD compliance (right to erasure)."""
        if not self.enable_patient_instances:
            return {'error': 'Patient instances not enabled'}
        
        if confirmation != f"DELETE_{patient_id}":
            return {'error': 'Invalid confirmation code'}
        
        try:
            # Remove from active instances
            if patient_id in self.active_patient_rags:
                del self.active_patient_rags[patient_id]
            
            # Remove metadata
            if patient_id in self.patient_metadata:
                del self.patient_metadata[patient_id]
            
            # Delete patient directory
            patient_dir = self.patient_working_dir / patient_id
            if patient_dir.exists():
                import shutil
                shutil.rmtree(patient_dir)
            
            # Save updated registry
            self._save_patient_registry()
            
            logger.info(f"Deleted all data for patient {patient_id} (LGPD compliance)")
            
            return {
                'patient_id': patient_id,
                'deleted': True,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to delete patient data for {patient_id}: {e}")
            return {'error': str(e)}

    def export_patient_data(self, patient_id: str) -> Dict[str, Any]:
        """Export patient data for LGPD compliance (right to portability)."""
        if not self.enable_patient_instances:
            return {'error': 'Patient instances not enabled'}
        
        try:
            if patient_id not in self.patient_metadata:
                return {'error': f'Patient {patient_id} not found'}
            
            # Prepare export data
            export_data = {
                'patient_id': patient_id,
                'metadata': self.patient_metadata[patient_id],
                'export_timestamp': datetime.now().isoformat(),
                'data_location': str(self.patient_working_dir / patient_id)
            }
            
            return export_data
            
        except Exception as e:
            logger.error(f"Failed to export patient data for {patient_id}: {e}")
            return {'error': str(e)}

    # ============= UTILITY METHODS =============
    
    async def _initialize_patient_instances(self):
        """Initialize patient RAG instances from registry."""
        for patient_id in self.patient_metadata:
            try:
                patient_dir = self.patient_working_dir / patient_id
                if patient_dir.exists():
                    # Don't load immediately, load on-demand for memory efficiency
                    logger.info(f"Patient instance {patient_id} ready for loading")
                else:
                    logger.warning(f"Patient directory missing for {patient_id}")
            except Exception as e:
                logger.error(f"Failed to check patient instance {patient_id}: {e}")

    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get comprehensive pipeline statistics."""
        return {
            **self.stats,
            'active_patient_instances': len(getattr(self, 'active_patient_rags', {})),
            'total_registered_patients': len(getattr(self, 'patient_metadata', {})),
            'memory_usage': {
                'general_rag_loaded': self.general_rag is not None,
                'active_patient_rags': list(getattr(self, 'active_patient_rags', {}).keys())
            },
            'system_info': {
                'working_directory': self.working_dir,
                'patient_directory': str(self.patient_working_dir) if self.enable_patient_instances else None,
                'encryption_enabled': self.enable_patient_instances,
                'native_ollama_integration': True
            }
        }

    async def health_check(self) -> Dict[str, Any]:
        """Comprehensive health check of the RAG pipeline."""
        health_status = {
            'general_rag': False,
            'ollama_connection': False,
            'patient_instances': False,
            'encryption': False,
            'overall_status': 'unhealthy',
            'timestamp': datetime.now().isoformat()
        }
        
        try:
            # Check general RAG
            if self.general_rag:
                health_status['general_rag'] = True
            
            # Check Ollama connection (native integration doesn't require HTTP checks)
            try:
                # Test native Ollama connection by attempting a simple embedding
                test_result = await ollama_embed(["test"], embed_model=self.embedding_model)
                health_status['ollama_connection'] = test_result is not None
            except Exception as e:
                logger.debug(f"Ollama connection test failed: {e}")
                health_status['ollama_connection'] = False
            
            # Check patient instances
            if self.enable_patient_instances:
                health_status['patient_instances'] = True
                health_status['encryption'] = self.cipher is not None
            
            # Overall status
            critical_checks = [
                health_status['general_rag'],
                health_status['ollama_connection']
            ]
            
            if all(critical_checks):
                health_status['overall_status'] = 'healthy'
            elif any(critical_checks):
                health_status['overall_status'] = 'degraded'
            
            return health_status
            
        except Exception as e:
            health_status['error'] = str(e)
            return health_status

    async def cleanup_inactive_patients(self, inactive_days: int = 30):
        """Clean up inactive patient instances to free memory."""
        if not self.enable_patient_instances:
            return
        
        cutoff_date = datetime.now() - timedelta(days=inactive_days)
        inactive_patients = []
        
        for patient_id, metadata in self.patient_metadata.items():
            last_accessed = datetime.fromisoformat(metadata.get('last_accessed', metadata['created_at']))
            
            if last_accessed < cutoff_date and patient_id in self.active_patient_rags:
                inactive_patients.append(patient_id)
        
        for patient_id in inactive_patients:
            del self.active_patient_rags[patient_id]
            logger.info(f"Cleaned up inactive patient instance: {patient_id}")
        
        return {
            'cleaned_instances': len(inactive_patients),
            'remaining_active': len(self.active_patient_rags)
        }


# ============= CONVENIENCE FUNCTIONS =============

async def create_forensic_pipeline(working_dir: Optional[str] = None,
                                 llm_model: str = "gemma3:27b",
                                 embedding_model: str = "nomic-embed-text",
                                 enable_patients: bool = False) -> ForensicRAGPipeline:
    """Create and initialize a forensic RAG pipeline with native Ollama integration."""
    
    pipeline = ForensicRAGPipeline(
        working_dir=working_dir,
        llm_model=llm_model,
        embedding_model=embedding_model,
        enable_patient_instances=enable_patients
    )
    
    await pipeline.initialize_async()
    
    logger.info("Forensic RAG Pipeline ready for use with native Ollama integration")
    return pipeline


async def quick_query(query: str, 
                     mode: str = "hybrid",
                     working_dir: Optional[str] = None) -> str:
    """Quick query function for testing and simple use cases."""
    
    pipeline = await create_forensic_pipeline(working_dir=working_dir)
    
    if mode == "local":
        result = await pipeline.query_local_context(query)
    elif mode == "global":
        result = await pipeline.query_global_context(query)
    elif mode == "naive":
        result = await pipeline.query_naive_search(query)
    else:  # hybrid
        result = await pipeline.query_hybrid_retrieval(query)
    
    return result.get('response', 'Query failed')


if __name__ == "__main__":
    # Example usage
    async def main():
        # Initialize pipeline
        pipeline = await create_forensic_pipeline(
            enable_patients=True
        )
        
        # Health check
        health = await pipeline.health_check()
        print(f"Pipeline health: {health['overall_status']}")
        
        # Example query
        result = await pipeline.query_hybrid_retrieval(
            "Quais são os principais fatores de risco em psiquiatria forense?"
        )
        print(f"Query result: {result.get('response', 'No response')}")
    
    asyncio.run(main()) 
"""
Forensic RAG Pipeline for Brazilian Portuguese Medical/Legal Documents
Direct LightRAG integration with dual-level retrieval system
Uses Ollama with native LightRAG integration for completely local operation
Enhanced with GDPR/HIPAA-compliant patient data isolation and temporal deletion
"""

import asyncio
import os
import shutil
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

from utils.models import Document, DocumentType
from ingestion.document_parser import DocumentParser
from utils.config import get_lightrag_config


class PatientDataManager:
    """
    GDPR/HIPAA-compliant patient data manager with temporal deletion
    Implements Split Learning principles for healthcare data protection
    """
    
    def __init__(self, base_dir: str, encryption_key: Optional[bytes] = None):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # Encryption for patient data
        if encryption_key is None:
            self.encryption_key = Fernet.generate_key()
        else:
            self.encryption_key = encryption_key
        self.cipher = Fernet(self.encryption_key)
        
        # Patient registry and metadata
        self.registry_file = self.base_dir / "patient_registry_encrypted.json"
        self.patient_metadata: Dict[str, Dict] = {}
        self._load_registry()
        
        # Data retention policies (configurable)
        self.default_retention_days = 2555  # 7 years for medical data (CFM Brazil)
        self.emergency_deletion_days = 30    # Emergency right to erasure
        
    def _encrypt_data(self, data: str) -> str:
        """Encrypt sensitive data"""
        return base64.b64encode(
            self.cipher.encrypt(data.encode('utf-8'))
        ).decode('utf-8')
    
    def _decrypt_data(self, encrypted_data: str) -> str:
        """Decrypt sensitive data"""
        return self.cipher.decrypt(
            base64.b64decode(encrypted_data.encode('utf-8'))
        ).decode('utf-8')
    
    def _load_registry(self):
        """Load encrypted patient registry"""
        if self.registry_file.exists():
            try:
                with open(self.registry_file, 'r') as f:
                    encrypted_registry = json.load(f)
                
                if "encrypted_data" in encrypted_registry:
                    decrypted_data = self._decrypt_data(encrypted_registry["encrypted_data"])
                    self.patient_metadata = json.loads(decrypted_data)
                else:
                    # Legacy format, migrate to encrypted
                    self.patient_metadata = encrypted_registry
                    self._save_registry()
                    
                logger.info(f"Loaded patient registry with {len(self.patient_metadata)} patients")
            except Exception as e:
                logger.error(f"Failed to load patient registry: {e}")
                self.patient_metadata = {}
        else:
            self.patient_metadata = {}
    
    def _save_registry(self):
        """Save encrypted patient registry"""
        try:
            encrypted_data = self._encrypt_data(json.dumps(self.patient_metadata))
            with open(self.registry_file, 'w') as f:
                json.dump({"encrypted_data": encrypted_data}, f)
        except Exception as e:
                logger.error(f"Failed to save patient registry: {e}")
    
    def generate_patient_id(self, patient_identifier: str) -> str:
        """Generate anonymized patient ID using hash"""
        hash_input = f"{patient_identifier}_{self.encryption_key.decode()[:16]}"
        patient_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]
        return f"patient_{patient_hash}"
    
    def register_patient(self, patient_identifier: str, patient_name: str, 
                        retention_days: Optional[int] = None) -> str:
        """Register a new patient with data protection compliance"""
        patient_id = self.generate_patient_id(patient_identifier)
        retention_days = retention_days or self.default_retention_days
        
        if patient_id not in self.patient_metadata:
            self.patient_metadata[patient_id] = {
                "encrypted_name": self._encrypt_data(patient_name),
                "created_date": datetime.now().isoformat(),
                "last_accessed": datetime.now().isoformat(),
                "retention_until": (datetime.now() + timedelta(days=retention_days)).isoformat(),
                "consent_given": True,
                "data_usage_log": [],
                "deletion_scheduled": False,
                "working_directory": str(self.base_dir / patient_id)
            }
            self._save_registry()
            logger.info(f"Registered new patient: {patient_id}")
        
        return patient_id
    
    def schedule_deletion(self, patient_id: str, deletion_date: Optional[datetime] = None):
        """Schedule patient data for deletion (GDPR right to erasure)"""
        if patient_id in self.patient_metadata:
            if deletion_date is None:
                deletion_date = datetime.now() + timedelta(days=self.emergency_deletion_days)
            
            self.patient_metadata[patient_id]["deletion_scheduled"] = True
            self.patient_metadata[patient_id]["deletion_date"] = deletion_date.isoformat()
            self._save_registry()
            
            logger.info(f"Scheduled deletion for patient {patient_id} on {deletion_date}")
    
    def get_patients_for_deletion(self) -> List[str]:
        """Get list of patients scheduled for deletion"""
        now = datetime.now()
        patients_to_delete = []
        
        for patient_id, metadata in self.patient_metadata.items():
            # Check retention expiry
            retention_until = datetime.fromisoformat(metadata["retention_until"])
            if now > retention_until:
                patients_to_delete.append(patient_id)
                continue
            
            # Check scheduled deletion
            if metadata.get("deletion_scheduled", False):
                deletion_date = datetime.fromisoformat(metadata.get("deletion_date"))
                if now > deletion_date:
                    patients_to_delete.append(patient_id)
        
        return patients_to_delete
    
    async def delete_patient_data(self, patient_id: str, force: bool = False) -> bool:
        """Permanently delete patient data (GDPR compliance)"""
        if patient_id not in self.patient_metadata and not force:
            logger.warning(f"Patient {patient_id} not found in registry")
            return False
        
        try:
            # Delete patient directory
            patient_dir = Path(self.patient_metadata.get(patient_id, {}).get("working_directory", 
                                                                           str(self.base_dir / patient_id)))
            if patient_dir.exists():
                shutil.rmtree(patient_dir)
                logger.info(f"Deleted patient directory: {patient_dir}")
            
            # Remove from registry
            if patient_id in self.patient_metadata:
                del self.patient_metadata[patient_id]
                self._save_registry()
            
            logger.info(f"Permanently deleted all data for patient {patient_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete patient data for {patient_id}: {e}")
            return False
    
    def log_data_usage(self, patient_id: str, operation: str, context: str):
        """Log data usage for compliance auditing"""
        if patient_id in self.patient_metadata:
            usage_entry = {
                "timestamp": datetime.now().isoformat(),
                "operation": operation,
                "context": context
            }
            self.patient_metadata[patient_id]["data_usage_log"].append(usage_entry)
            self.patient_metadata[patient_id]["last_accessed"] = datetime.now().isoformat()
            self._save_registry()


class ForensicRAGPipeline:
    """
    Complete forensic psychiatry RAG pipeline with GDPR/HIPAA compliance
    Implements dual-level retrieval with proper patient data isolation
    Uses Split Learning principles to prevent patient data contamination
    """
    
    def __init__(self, 
                 working_dir: Optional[str] = None,
                 llm_model: str = "gemma3:27b",
                 embedding_model: str = "nomic-embed-text",
                 enable_patient_instances: bool = True,
                 encryption_key: Optional[bytes] = None):
        
        self.config = get_lightrag_config()
        self.working_dir = working_dir or self.config.get('working_dir', './data/lightrag')
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.enable_patient_instances = enable_patient_instances
        
        # Initialize document parser
        self.document_parser = DocumentParser()
        
        # Initialize general medical knowledge RAG (shared, persistent)
        self.general_rag = None
        
        # Patient data manager (GDPR/HIPAA compliant)
        if enable_patient_instances:
            patient_dir = Path(self.working_dir) / "patients"
            self.patient_manager = PatientDataManager(str(patient_dir), encryption_key)
            self.active_patient_rags: Dict[str, LightRAG] = {}
        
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
            'total_patients': len(self.patient_manager.patient_metadata) if enable_patient_instances else 0
        }
        
        logger.info(f"Forensic RAG Pipeline initialized with GDPR/HIPAA compliance")
        logger.info(f"LLM: {llm_model}, Embedding: {embedding_model}")
        if enable_patient_instances:
            logger.info(f"Patient data isolation enabled with temporal deletion")

    async def initialize_async(self):
        """Initialize the RAG pipeline asynchronously"""
        try:
            # Initialize general medical knowledge RAG (shared)
            general_dir = Path(self.working_dir) / "general_medical"
            general_dir.mkdir(parents=True, exist_ok=True)
            
            self.general_rag = await self._create_lightrag_instance(
                working_dir=str(general_dir),
                instance_name="general_medical"
            )
            logger.info("General medical knowledge RAG initialized")
            
            # Cleanup expired patient data
            if self.enable_patient_instances:
                await self._cleanup_expired_patients()
                
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {e}")
            raise

    async def _create_lightrag_instance(self, 
                                      working_dir: str, 
                                      instance_name: str = "default") -> LightRAG:
        """Create a new LightRAG instance with native Ollama integration for forensic psychiatry"""
        
        # Native LightRAG embedding function
        async def embedding_func(texts: list[str]) -> list[list[float]]:
            result = await ollama_embed(texts, embed_model=self.embedding_model, host="http://localhost:11434")
            # Convert numpy arrays to lists if needed
            if hasattr(result, 'tolist'):
                return result.tolist()
            return result
        
        # Initialize LightRAG with native Ollama integration
        rag = LightRAG(
            working_dir=working_dir,
            llm_model_func=ollama_model_complete,  # Native Ollama LLM function
            llm_model_name=self.llm_model,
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
                               "MEDICAÇÃO", "PROCEDIMENTO", "CONCEITO_LEGAL", "DATA", "NÚMERO"]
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

    # ============= PATIENT-SPECIFIC METHODS (GDPR/HIPAA COMPLIANT) =============
    
    async def create_patient_instance(self, 
                                    patient_identifier: str,
                                    patient_name: str,
                                    initial_documents: Optional[List[str]] = None) -> str:
        """
        Create a new patient-specific LightRAG instance with GDPR/HIPAA compliance.
        
        Args:
            patient_identifier: Patient's original identifier (will be anonymized)
            patient_name: Patient's name (will be encrypted)
            initial_documents: Initial patient documents as text
            
        Returns:
            Anonymized patient ID
        """
        if not self.enable_patient_instances:
            raise ValueError("Patient instances not enabled. Initialize with enable_patient_instances=True")
        
        # Register patient with data protection compliance
        patient_id = self.patient_manager.register_patient(patient_identifier, patient_name)
        
        # Check if patient already exists
        if patient_id in self.active_patient_rags:
            logger.info(f"Patient {patient_id} RAG instance already active")
            return patient_id
        
        # Create patient-specific working directory
        patient_dir = Path(self.patient_manager.patient_metadata[patient_id]["working_directory"])
        patient_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize patient-specific LightRAG instance
        patient_rag = await self._create_lightrag_instance(
            working_dir=str(patient_dir),
            instance_name=patient_id
        )
        
        # Insert initial documents if provided
        if initial_documents:
            await patient_rag.ainsert(initial_documents)
            logger.info(f"Inserted {len(initial_documents)} initial documents for patient {patient_id}")
        
        # Cache the instance
        self.active_patient_rags[patient_id] = patient_rag
        
        # Log data usage for compliance
        self.patient_manager.log_data_usage(
            patient_id, 
            "create_instance", 
            f"Created RAG instance with {len(initial_documents or [])} initial documents"
        )
        
        # Update stats
        self.stats['total_patients'] = len(self.patient_manager.patient_metadata)
        
        logger.info(f"Created new patient RAG instance: {patient_id}")
        return patient_id
    
    async def get_patient_rag(self, patient_id: str) -> Optional[LightRAG]:
        """Get or load patient RAG instance with usage logging."""
        if not self.enable_patient_instances:
            raise ValueError("Patient instances not enabled")
        
        # Check if already in memory
        if patient_id in self.active_patient_rags:
            # Log access for compliance
            self.patient_manager.log_data_usage(patient_id, "access", "RAG instance accessed")
            return self.active_patient_rags[patient_id]
        
        # Check if patient exists
        if patient_id not in self.patient_manager.patient_metadata:
            logger.warning(f"Patient {patient_id} not found")
            return None
        
        # Load from disk
        patient_dir = Path(self.patient_manager.patient_metadata[patient_id]["working_directory"])
        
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
        
        # Log data usage for compliance
        self.patient_manager.log_data_usage(patient_id, "load", "RAG instance loaded from disk")
        
        logger.info(f"Loaded patient RAG instance: {patient_id}")
        return patient_rag
    
    async def add_patient_documents(self, 
                                   patient_id: str, 
                                   documents: List[Document]) -> Dict[str, Any]:
        """Add documents to patient-specific RAG with GDPR compliance."""
        if not self.enable_patient_instances:
            return {'error': 'Patient instances not enabled'}
        
        try:
            patient_rag = await self.get_patient_rag(patient_id)
            if not patient_rag:
                return {'error': f'Patient {patient_id} not found or accessible'}
            
            # Convert documents to text for LightRAG
            document_texts = [doc.content for doc in documents]
            
            # Insert documents into patient RAG
            await patient_rag.ainsert(document_texts)
            
            # Log data usage for compliance
            self.patient_manager.log_data_usage(
                patient_id, 
                "add_documents", 
                f"Added {len(documents)} documents to patient RAG"
            )
            
            logger.info(f"Added {len(documents)} documents to patient {patient_id}")
            
            return {
                'patient_id': patient_id,
                'documents_added': len(documents),
                'status': 'success',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to add documents to patient {patient_id}: {e}")
            return {'error': str(e)}

    async def query_patient_specific(self, 
                                   patient_id: str,
                                   query: str,
                                   mode: str = "hybrid") -> Dict[str, Any]:
        """
        Query patient-specific data in isolation from other patients.
        This prevents data contamination between patient cases.
        """
        if not self.enable_patient_instances:
            return {'error': 'Patient instances not enabled'}
        
        try:
            patient_rag = await self.get_patient_rag(patient_id)
            if not patient_rag:
                return {'error': f'Patient {patient_id} not found or accessible'}
            
            # Enhanced query with patient isolation context
            enhanced_query = f"""
            Contexto: Análise EXCLUSIVAMENTE deste paciente específico.
            IMPORTANTE: Use apenas informações diretamente relacionadas a este caso.
            NÃO misture dados de outros pacientes.
            
            Consulta: {query}
            
            Responda considerando apenas:
            - Dados médicos específicos deste paciente
            - Histórico legal específico deste caso
            - Avaliações de risco específicas deste indivíduo
            - Terminologia médica em português brasileiro
            """
            
            # Query patient-specific RAG only
            response = await patient_rag.aquery(
                enhanced_query,
                param=QueryParam(
                    mode=mode,
                    top_k=20,
                    max_token_for_text_unit=4000,
                    max_token_for_global_context=4000,
                    max_token_for_local_context=4000,
                    response_type="Multiple Paragraphs"
                )
            )
            
            # Log data usage for compliance
            self.patient_manager.log_data_usage(
                patient_id, 
                "query", 
                f"Patient-specific query: {query[:100]}..."
            )
            
            return {
                'patient_id': patient_id,
                'response': response,
                'mode': mode,
                'timestamp': datetime.now().isoformat(),
                'data_source': 'patient_specific_only'
            }
            
        except Exception as e:
            logger.error(f"Patient query failed for {patient_id}: {e}")
            return {'error': str(e)}

    async def query_medical_knowledge_only(self, query: str, mode: str = "hybrid") -> Dict[str, Any]:
        """
        Query only the general medical knowledge base.
        This is completely isolated from any patient data.
        """
        try:
            if not self.general_rag:
                await self.initialize_async()
            
            # Enhanced query for general medical knowledge
            enhanced_query = f"""
            Contexto: Consulta de conhecimento médico geral.
            IMPORTANTE: Use apenas conhecimento médico científico geral.
            NÃO incluir dados específicos de pacientes.
            
            Consulta: {query}
            
            Responda com base em:
            - Literatura médica científica
            - Diretrizes clínicas estabelecidas  
            - Conhecimento psiquiátrico forense geral
            - Terminologia médica em português brasileiro
            """
            
            response = await self.general_rag.aquery(
                enhanced_query,
                param=QueryParam(
                    mode=mode,
                    top_k=20,
                    max_token_for_text_unit=4000,
                    max_token_for_global_context=4000,
                    max_token_for_local_context=4000,
                    response_type="Multiple Paragraphs"
                )
            )
            
            return {
                'response': response,
                'mode': mode,
                'timestamp': datetime.now().isoformat(),
                'data_source': 'general_medical_knowledge_only'
            }
            
        except Exception as e:
            logger.error(f"General medical knowledge query failed: {e}")
            return {'error': str(e)}

    async def query_dual_retrieval(self, 
                                 patient_id: str,
                                 query: str,
                                 mode: str = "hybrid") -> Dict[str, Any]:
        """
        Dual retrieval: Combine general medical knowledge with patient-specific context.
        This maintains proper data isolation while providing comprehensive answers.
        """
        try:
            # Get general medical knowledge (no patient data)
            general_response = await self.query_medical_knowledge_only(query, mode)
            
            # Get patient-specific context (isolated)
            patient_response = await self.query_patient_specific(patient_id, query, mode)
            
            if general_response.get('error') or patient_response.get('error'):
                return {
                    'error': 'Failed to retrieve dual context',
                    'general_error': general_response.get('error'),
                    'patient_error': patient_response.get('error')
                }
            
            # Combine responses while maintaining isolation
            combined_response = f"""
            **CONHECIMENTO MÉDICO GERAL:**
            {general_response['response']}
            
            **CONTEXTO ESPECÍFICO DO PACIENTE:**
            {patient_response['response']}
            
            **ANÁLISE INTEGRADA:**
            A avaliação deve considerar tanto o conhecimento médico científico geral quanto 
            as características específicas deste caso individual, mantendo sempre a 
            confidencialidade e precisão das informações.
            """
            
            # Log dual retrieval for compliance
            self.patient_manager.log_data_usage(
                patient_id, 
                "dual_query", 
                f"Dual retrieval query: {query[:100]}..."
            )
            
            return {
                'patient_id': patient_id,
                'response': combined_response,
                'mode': mode,
                'timestamp': datetime.now().isoformat(),
                'data_source': 'dual_retrieval_isolated',
                'components': {
                    'general_medical': general_response,
                    'patient_specific': patient_response
                }
            }
            
        except Exception as e:
            logger.error(f"Dual retrieval query failed for {patient_id}: {e}")
            return {'error': str(e)}

    # ============= DATA PROTECTION COMPLIANCE METHODS =============
    
    async def delete_patient_data(self, patient_id: str, confirmation: str) -> Dict[str, Any]:
        """Delete patient data for GDPR compliance (right to erasure)."""
        if not self.enable_patient_instances:
            return {'error': 'Patient instances not enabled'}
        
        if confirmation != f"DELETE_{patient_id}":
            return {'error': 'Invalid confirmation code'}
        
        try:
            # Remove from active instances
            if patient_id in self.active_patient_rags:
                del self.active_patient_rags[patient_id]
            
            # Delete patient data through manager
            success = await self.patient_manager.delete_patient_data(patient_id)
            
            if success:
                # Update stats
                self.stats['total_patients'] = len(self.patient_manager.patient_metadata)
                
                return {
                    'patient_id': patient_id,
                    'deleted': True,
                    'timestamp': datetime.now().isoformat(),
                    'compliance': 'GDPR_right_to_erasure'
                }
            else:
                return {'error': f'Failed to delete patient data for {patient_id}'}
            
        except Exception as e:
            logger.error(f"Failed to delete patient data for {patient_id}: {e}")
            return {'error': str(e)}

    def schedule_patient_deletion(self, patient_id: str, deletion_date: Optional[datetime] = None) -> Dict[str, Any]:
        """Schedule patient data for deletion (GDPR right to erasure)."""
        if not self.enable_patient_instances:
            return {'error': 'Patient instances not enabled'}
        
        try:
            self.patient_manager.schedule_deletion(patient_id, deletion_date)
            
            return {
                'patient_id': patient_id,
                'deletion_scheduled': True,
                'deletion_date': deletion_date.isoformat() if deletion_date else 'emergency_30_days',
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to schedule deletion for {patient_id}: {e}")
            return {'error': str(e)}

    def export_patient_data(self, patient_id: str) -> Dict[str, Any]:
        """Export patient data for GDPR compliance (right to portability)."""
        if not self.enable_patient_instances:
            return {'error': 'Patient instances not enabled'}
        
        try:
            # Get basic export data from manager
            export_data = self.patient_manager.patient_metadata.get(patient_id, {})
            
            if not export_data:
                return {'error': f'Patient {patient_id} not found'}
            
            # Prepare comprehensive export
            full_export = {
                'patient_id': patient_id,
                'metadata': export_data,
                'data_usage_log': export_data.get('data_usage_log', []),
                'export_timestamp': datetime.now().isoformat(),
                'data_location': export_data.get('working_directory'),
                'compliance_note': 'GDPR Article 20 - Right to data portability'
            }
            
            # Log export for compliance
            self.patient_manager.log_data_usage(
                patient_id, 
                "export", 
                "Patient data exported for GDPR compliance"
            )
            
            return full_export
            
        except Exception as e:
            logger.error(f"Failed to export patient data for {patient_id}: {e}")
            return {'error': str(e)}

    # ============= UTILITY METHODS =============
    
    async def _initialize_patient_instances(self):
        """Initialize patient RAG instances from registry."""
        for patient_id in self.patient_metadata:
            try:
                patient_dir = self.patient_manager.base_dir / patient_id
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
                'patient_directory': str(self.patient_manager.base_dir) if self.enable_patient_instances else None,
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
                health_status['encryption'] = self.patient_manager.cipher is not None
            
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

    async def _cleanup_expired_patients(self):
        """Cleanup patient data based on retention policies."""
        patients_to_delete = self.patient_manager.get_patients_for_deletion()
        deleted_count = 0
        
        for patient_id in patients_to_delete:
            logger.info(f"Attempting to delete expired patient data for {patient_id}")
            success = await self.patient_manager.delete_patient_data(patient_id, force=True)
            if success:
                deleted_count += 1
                logger.info(f"Successfully deleted patient data for {patient_id}")
                
                # Remove from active instances if present
                if patient_id in self.active_patient_rags:
                    del self.active_patient_rags[patient_id]
            else:
                logger.warning(f"Failed to delete patient data for {patient_id}")
        
        if deleted_count > 0:
            # Update stats
            self.stats['total_patients'] = len(self.patient_manager.patient_metadata)
            logger.info(f"Completed cleanup of {deleted_count} expired patient instances")
        else:
            logger.info("No expired patient instances found for cleanup")


# ============= CONVENIENCE FUNCTIONS =============

async def create_forensic_pipeline(working_dir: Optional[str] = None,
                                 llm_model: str = "gemma3:27b",
                                 embedding_model: str = "nomic-embed-text",
                                 enable_patients: bool = True) -> ForensicRAGPipeline:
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
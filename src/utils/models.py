"""
Data models for Forensic Psychiatry RAG System
All models include validation and Portuguese language support
"""

from datetime import datetime
from typing import List, Optional, Dict, Any, Union
from enum import Enum
from pydantic import BaseModel, Field, validator
import re


class DocumentType(str, Enum):
    """Supported document types for the forensic psychiatry system"""
    LEGAL_RECORD = "legal_record"
    COURT_DOCUMENT = "court_document"
    MEDICAL_RECORD = "medical_record"
    CONSULTATION_TRANSCRIPT = "consultation_transcript"
    PSYCHIATRIC_EVALUATION = "psychiatric_evaluation"
    POLICE_REPORT = "police_report"
    WITNESS_STATEMENT = "witness_statement"
    EXPERT_REPORT = "expert_report"


class EntityType(str, Enum):
    """Entity types for knowledge graph"""
    PERSON = "Person"
    CRIME = "Crime"
    LEGAL_PROCEEDING = "LegalProceeding"
    MEDICAL_CONSULTATION = "MedicalConsultation"
    DIAGNOSIS = "Diagnosis"
    MEDICATION = "Medication"
    INSTITUTION = "Institution"
    DOCUMENT = "Document"
    LOCATION = "Location"
    DATE = "Date"


class RelationshipType(str, Enum):
    """Relationship types for knowledge graph"""
    COMMITTED_BY = "COMMITTED_BY"
    PRESCRIBED_TO = "PRESCRIBED_TO"
    DIAGNOSED_WITH = "DIAGNOSED_WITH"
    CONSULTED_BY = "CONSULTED_BY"
    DOCUMENTED_IN = "DOCUMENTED_IN"
    RELATED_TO = "RELATED_TO"
    WORKED_AT = "WORKED_AT"
    INVOLVED_IN = "INVOLVED_IN"
    OCCURRED_AT = "OCCURRED_AT"
    REFERRED_TO = "REFERRED_TO"


class Document(BaseModel):
    """Base document model with validation"""
    id: str = Field(..., description="Unique document identifier")
    document_type: DocumentType = Field(..., description="Type of document")
    content: str = Field(..., min_length=10, description="Document content in Portuguese")
    source: str = Field(..., description="Source of the document")
    date: datetime = Field(..., description="Document date")
    language: str = Field(default="pt-BR", description="Document language")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    
    @validator('content')
    def validate_portuguese_content(cls, v):
        """Validate that content contains Portuguese text"""
        if not v or len(v.strip()) < 10:
            raise ValueError("Content must be at least 10 characters long")
        
        # Basic Portuguese character validation
        portuguese_chars = re.findall(r'[àáâãçéêíóôõúüñ]', v.lower())
        if len(portuguese_chars) < 2:  # At least some Portuguese characters
            # This is a warning, not an error, as some documents might be in other languages
            pass
        
        return v.strip()
    
    @validator('date')
    def validate_date(cls, v):
        """Validate document date"""
        if v > datetime.now():
            raise ValueError("Document date cannot be in the future")
        return v


class LegalDocument(Document):
    """Legal document specific model"""
    document_type: DocumentType = Field(default=DocumentType.LEGAL_RECORD)
    case_number: Optional[str] = Field(None, description="Legal case number")
    court: Optional[str] = Field(None, description="Court name")
    judge: Optional[str] = Field(None, description="Judge name")
    defendant: Optional[str] = Field(None, description="Defendant name")
    plaintiff: Optional[str] = Field(None, description="Plaintiff name")
    legal_proceedings: List[str] = Field(default_factory=list, description="List of legal proceedings")


class ConsultationTranscript(Document):
    """Psychiatric consultation transcript model"""
    document_type: DocumentType = Field(default=DocumentType.CONSULTATION_TRANSCRIPT)
    psychiatrist: str = Field(..., description="Psychiatrist name")
    patient: str = Field(..., description="Patient name")
    duration_minutes: Optional[int] = Field(None, description="Consultation duration in minutes")
    consultation_type: Optional[str] = Field(None, description="Type of consultation")
    diagnosis_mentioned: List[str] = Field(default_factory=list, description="Diagnoses mentioned")
    medications_mentioned: List[str] = Field(default_factory=list, description="Medications mentioned")
    
    @validator('duration_minutes')
    def validate_duration(cls, v):
        """Validate consultation duration"""
        if v is not None and (v < 1 or v > 480):  # 1 minute to 8 hours
            raise ValueError("Duration must be between 1 and 480 minutes")
        return v


class Entity(BaseModel):
    """Entity model for knowledge graph"""
    id: str = Field(..., description="Unique entity identifier")
    name: str = Field(..., description="Entity name")
    entity_type: EntityType = Field(..., description="Type of entity")
    properties: Dict[str, Any] = Field(default_factory=dict, description="Entity properties")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Entity extraction confidence")
    
    @validator('name')
    def validate_name(cls, v):
        """Validate entity name"""
        if not v or len(v.strip()) < 1:
            raise ValueError("Entity name cannot be empty")
        return v.strip()


class Relationship(BaseModel):
    """Relationship model for knowledge graph"""
    id: str = Field(..., description="Unique relationship identifier")
    source_entity_id: str = Field(..., description="Source entity ID")
    target_entity_id: str = Field(..., description="Target entity ID")
    relationship_type: RelationshipType = Field(..., description="Type of relationship")
    properties: Dict[str, Any] = Field(default_factory=dict, description="Relationship properties")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Relationship confidence")


class TextChunk(BaseModel):
    """Text chunk for vector embedding"""
    id: str = Field(..., description="Unique chunk identifier")
    document_id: str = Field(..., description="Source document ID")
    content: str = Field(..., min_length=10, description="Chunk content")
    chunk_index: int = Field(..., ge=0, description="Chunk position in document")
    start_char: int = Field(..., ge=0, description="Start character position")
    end_char: int = Field(..., ge=0, description="End character position")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Chunk metadata")
    
    @validator('end_char')
    def validate_char_positions(cls, v, values):
        """Validate character positions"""
        if 'start_char' in values and v <= values['start_char']:
            raise ValueError("End character must be greater than start character")
        return v


class EmbeddingResult(BaseModel):
    """Result of embedding process"""
    chunk_id: str = Field(..., description="Chunk ID")
    embedding: List[float] = Field(..., description="Vector embedding")
    model_name: str = Field(..., description="Model used for embedding")
    embedding_dimension: int = Field(..., description="Embedding dimension")
    processing_time: float = Field(..., description="Processing time in seconds")


class ProcessingResult(BaseModel):
    """Result of document processing"""
    document_id: str = Field(..., description="Processed document ID")
    success: bool = Field(..., description="Processing success status")
    entities: List[Entity] = Field(default_factory=list, description="Extracted entities")
    relationships: List[Relationship] = Field(default_factory=list, description="Extracted relationships")
    chunks: List[TextChunk] = Field(default_factory=list, description="Text chunks")
    embeddings: List[EmbeddingResult] = Field(default_factory=list, description="Generated embeddings")
    errors: List[str] = Field(default_factory=list, description="Processing errors")
    processing_time: float = Field(..., description="Total processing time in seconds")


class SecurityContext(BaseModel):
    """Security context for data protection"""
    user_id: Optional[str] = Field(None, description="User identifier")
    access_level: str = Field(default="read", description="Access level")
    encryption_enabled: bool = Field(default=True, description="Encryption status")
    audit_required: bool = Field(default=True, description="Audit logging required")
    data_retention_days: int = Field(default=2555, description="Data retention period")


class Configuration(BaseModel):
    """System configuration model"""
    security: SecurityContext = Field(default_factory=SecurityContext)
    max_chunk_size: int = Field(default=1000, description="Maximum chunk size")
    min_chunk_size: int = Field(default=100, description="Minimum chunk size")
    overlap_size: int = Field(default=50, description="Chunk overlap size")
    batch_size: int = Field(default=32, description="Processing batch size")
    language: str = Field(default="pt-BR", description="Primary language") 
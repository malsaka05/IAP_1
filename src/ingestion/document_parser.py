"""
Document parser for Forensic Psychiatry RAG System
Handles multiple file formats with Portuguese text processing
"""

import os
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from datetime import datetime
import uuid

# Document processing libraries
import PyPDF2
from docx import Document as DocxDocument
import pandas as pd
from loguru import logger

# Local imports
from ..utils.models import (
    Document, LegalDocument, ConsultationTranscript, 
    DocumentType, ProcessingResult
)
from ..utils.config import get_document_processing_config, get_validation_config


class DocumentParser:
    """Multi-format document parser with Portuguese text processing"""
    
    def __init__(self):
        self.config = get_document_processing_config()
        self.validation_config = get_validation_config()
        self.supported_formats = self.config.get('supported_formats', [])
        self.text_cleaning_config = self.config.get('text_cleaning', {})
        self.portuguese_config = self.config.get('portuguese', {})
        
    def parse_document(self, file_path: str, document_type: Optional[DocumentType] = None) -> Document:
        """Parse a document from file path"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Determine file format
        file_extension = file_path.suffix.lower().lstrip('.')
        
        if file_extension not in self.supported_formats:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        # Generate document ID
        doc_id = str(uuid.uuid4())
        
        # Extract content based on file type
        if file_extension == 'pdf':
            content = self._parse_pdf(file_path)
        elif file_extension == 'docx':
            content = self._parse_docx(file_path)
        elif file_extension == 'txt':
            content = self._parse_txt(file_path)
        elif file_extension == 'json':
            content = self._parse_json(file_path)
        elif file_extension == 'xlsx':
            content = self._parse_xlsx(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        # Clean and process text
        cleaned_content = self._clean_text(content)
        
        # Determine document type if not provided
        if document_type is None:
            document_type = self._infer_document_type(file_path, cleaned_content)
        
        # Create document object
        if document_type == DocumentType.CONSULTATION_TRANSCRIPT:
            return self._create_consultation_transcript(doc_id, cleaned_content, file_path)
        elif document_type in [DocumentType.LEGAL_RECORD, DocumentType.COURT_DOCUMENT]:
            return self._create_legal_document(doc_id, cleaned_content, file_path, document_type)
        else:
            return self._create_generic_document(doc_id, cleaned_content, file_path, document_type)
    
    def _parse_pdf(self, file_path: Path) -> str:
        """Parse PDF file and extract text"""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                
                logger.info(f"PDF parsed successfully: {file_path}")
                return text
                
        except Exception as e:
            logger.error(f"Error parsing PDF {file_path}: {e}")
            raise
    
    def _parse_docx(self, file_path: Path) -> str:
        """Parse DOCX file and extract text"""
        try:
            doc = DocxDocument(file_path)
            text = ""
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text += paragraph.text + "\n"
            
            # Extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            text += cell.text + "\n"
            
            logger.info(f"DOCX parsed successfully: {file_path}")
            return text
            
        except Exception as e:
            logger.error(f"Error parsing DOCX {file_path}: {e}")
            raise
    
    def _parse_txt(self, file_path: Path) -> str:
        """Parse TXT file and extract text"""
        try:
            # Try UTF-8 first
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    content = file.read()
            except UnicodeDecodeError:
                # Try Latin-1 if UTF-8 fails
                with open(file_path, 'r', encoding='latin-1') as file:
                    content = file.read()
            
            logger.info(f"TXT parsed successfully: {file_path}")
            return content
            
        except Exception as e:
            logger.error(f"Error parsing TXT {file_path}: {e}")
            raise
    
    def _parse_json(self, file_path: Path) -> str:
        """Parse JSON file and extract text"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
            
            # Handle different JSON structures
            if isinstance(data, dict):
                # Extract text from common fields
                text_fields = ['text', 'content', 'transcript', 'description', 'summary']
                text_parts = []
                
                for field in text_fields:
                    if field in data and data[field]:
                        text_parts.append(str(data[field]))
                
                # If no common fields found, convert entire dict to string
                if not text_parts:
                    text_parts.append(json.dumps(data, ensure_ascii=False, indent=2))
                
                content = "\n".join(text_parts)
                
            elif isinstance(data, list):
                # Handle list of objects
                text_parts = []
                for item in data:
                    if isinstance(item, dict):
                        for field in ['text', 'content', 'transcript']:
                            if field in item and item[field]:
                                text_parts.append(str(item[field]))
                    else:
                        text_parts.append(str(item))
                
                content = "\n".join(text_parts)
            else:
                content = str(data)
            
            logger.info(f"JSON parsed successfully: {file_path}")
            return content
            
        except Exception as e:
            logger.error(f"Error parsing JSON {file_path}: {e}")
            raise
    
    def _parse_xlsx(self, file_path: Path) -> str:
        """Parse XLSX file and extract text"""
        try:
            # Read all sheets
            excel_file = pd.ExcelFile(file_path)
            text_parts = []
            
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                
                # Convert DataFrame to text
                sheet_text = df.to_string(index=False, header=True)
                if sheet_text.strip():
                    text_parts.append(f"Sheet: {sheet_name}\n{sheet_text}")
            
            content = "\n\n".join(text_parts)
            logger.info(f"XLSX parsed successfully: {file_path}")
            return content
            
        except Exception as e:
            logger.error(f"Error parsing XLSX {file_path}: {e}")
            raise
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text according to configuration"""
        if not text:
            return ""
        
        # Apply text cleaning based on configuration
        if self.text_cleaning_config.get('normalize_whitespace', True):
            # Normalize whitespace
            text = re.sub(r'\s+', ' ', text)
            text = re.sub(r'\n\s*\n', '\n\n', text)
        
        if self.text_cleaning_config.get('remove_special_chars', True):
            # Remove special characters but keep Portuguese accents
            text = re.sub(r'[^\w\sàáâãçéêíóôõúüñÀÁÂÃÇÉÊÍÓÔÕÚÜÑ.,;:!?()\-]', ' ', text)
        
        # Portuguese-specific processing
        if self.portuguese_config.get('normalize_unicode', True):
            # Normalize unicode characters
            import unicodedata
            text = unicodedata.normalize('NFKC', text)
        
        # Remove excessive line breaks
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    def _infer_document_type(self, file_path: Path, content: str) -> DocumentType:
        """Infer document type based on content and filename"""
        content_lower = content.lower()
        filename_lower = file_path.name.lower()
        
        # Check for consultation transcript indicators
        if any(term in content_lower for term in ['consulta', 'psiquiatra', 'paciente', 'transcrição']):
            return DocumentType.CONSULTATION_TRANSCRIPT
        
        # Check for legal document indicators
        if any(term in content_lower for term in ['processo', 'sentença', 'tribunal', 'juiz', 'acusação']):
            return DocumentType.LEGAL_RECORD
        
        # Check for medical record indicators
        if any(term in content_lower for term in ['prontuário', 'diagnóstico', 'tratamento', 'medicação']):
            return DocumentType.MEDICAL_RECORD
        
        # Check filename patterns
        if 'transcrição' in filename_lower or 'consulta' in filename_lower:
            return DocumentType.CONSULTATION_TRANSCRIPT
        
        if 'processo' in filename_lower or 'sentença' in filename_lower:
            return DocumentType.LEGAL_RECORD
        
        if 'prontuário' in filename_lower or 'médico' in filename_lower:
            return DocumentType.MEDICAL_RECORD
        
        # Default to generic document
        return DocumentType.LEGAL_RECORD
    
    def _create_consultation_transcript(self, doc_id: str, content: str, file_path: Path) -> ConsultationTranscript:
        """Create consultation transcript document"""
        # Extract metadata from content
        metadata = self._extract_consultation_metadata(content)
        
        return ConsultationTranscript(
            id=doc_id,
            content=content,
            source=str(file_path),
            date=metadata.get('date', datetime.now()),
            psychiatrist=metadata.get('psychiatrist', ''),
            patient=metadata.get('patient', ''),
            duration_minutes=metadata.get('duration_minutes'),
            consultation_type=metadata.get('consultation_type'),
            diagnosis_mentioned=metadata.get('diagnosis_mentioned', []),
            medications_mentioned=metadata.get('medications_mentioned', []),
            metadata=metadata
        )
    
    def _create_legal_document(self, doc_id: str, content: str, file_path: Path, doc_type: DocumentType) -> LegalDocument:
        """Create legal document"""
        # Extract metadata from content
        metadata = self._extract_legal_metadata(content)
        
        return LegalDocument(
            id=doc_id,
            document_type=doc_type,
            content=content,
            source=str(file_path),
            date=metadata.get('date', datetime.now()),
            case_number=metadata.get('case_number'),
            court=metadata.get('court'),
            judge=metadata.get('judge'),
            defendant=metadata.get('defendant'),
            plaintiff=metadata.get('plaintiff'),
            legal_proceedings=metadata.get('legal_proceedings', []),
            metadata=metadata
        )
    
    def _create_generic_document(self, doc_id: str, content: str, file_path: Path, doc_type: DocumentType) -> Document:
        """Create generic document"""
        return Document(
            id=doc_id,
            document_type=doc_type,
            content=content,
            source=str(file_path),
            date=datetime.now(),
            metadata={'file_size': file_path.stat().st_size}
        )
    
    def _extract_consultation_metadata(self, content: str) -> Dict[str, Any]:
        """Extract metadata from consultation transcript"""
        metadata = {}
        
        # Extract date patterns
        date_patterns = [
            r'(\d{1,2}/\d{1,2}/\d{4})',
            r'(\d{1,2}-\d{1,2}-\d{4})',
            r'(\d{4}-\d{1,2}-\d{1,2})'
        ]
        
        for pattern in date_patterns:
            match = re.search(pattern, content)
            if match:
                try:
                    metadata['date'] = datetime.strptime(match.group(1), '%d/%m/%Y')
                    break
                except ValueError:
                    try:
                        metadata['date'] = datetime.strptime(match.group(1), '%Y-%m-%d')
                        break
                    except ValueError:
                        continue
        
        # Extract psychiatrist and patient names
        # This is a simplified extraction - in practice, you'd use NER
        lines = content.split('\n')
        for line in lines:
            if 'psiquiatra' in line.lower() or 'dr.' in line.lower():
                metadata['psychiatrist'] = line.strip()
            elif 'paciente' in line.lower():
                metadata['patient'] = line.strip()
        
        # Extract duration
        duration_match = re.search(r'(\d+)\s*minutos?', content.lower())
        if duration_match:
            metadata['duration_minutes'] = int(duration_match.group(1))
        
        return metadata
    
    def _extract_legal_metadata(self, content: str) -> Dict[str, Any]:
        """Extract metadata from legal document"""
        metadata = {}
        
        # Extract case number
        case_patterns = [
            r'processo[:\s]*n[º°]?\s*([0-9.-]+)',
            r'processo[:\s]*([0-9.-]+)',
            r'n[º°]?\s*([0-9.-]+)'
        ]
        
        for pattern in case_patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                metadata['case_number'] = match.group(1)
                break
        
        # Extract court name
        court_patterns = [
            r'tribunal[:\s]*([^,\n]+)',
            r'juízo[:\s]*([^,\n]+)'
        ]
        
        for pattern in court_patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                metadata['court'] = match.group(1).strip()
                break
        
        # Extract judge name
        judge_patterns = [
            r'juiz[:\s]*([^,\n]+)',
            r'desembargador[:\s]*([^,\n]+)'
        ]
        
        for pattern in judge_patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                metadata['judge'] = match.group(1).strip()
                break
        
        return metadata
    
    def validate_document(self, document: Document) -> bool:
        """Validate document according to configuration"""
        validation_config = self.validation_config
        
        # Check required fields
        required_fields = validation_config.get('required_fields', [])
        for field in required_fields:
            if not hasattr(document, field) or not getattr(document, field):
                logger.warning(f"Missing required field: {field}")
                return False
        
        # Check content validation
        content_validation = validation_config.get('content_validation', {})
        min_length = content_validation.get('min_length', 10)
        max_length = content_validation.get('max_length', 100000)
        
        if len(document.content) < min_length:
            logger.warning(f"Content too short: {len(document.content)} < {min_length}")
            return False
        
        if len(document.content) > max_length:
            logger.warning(f"Content too long: {len(document.content)} > {max_length}")
            return False
        
        return True


# Utility function for batch processing
def parse_documents_batch(file_paths: List[str], document_types: Optional[List[DocumentType]] = None) -> List[ProcessingResult]:
    """Parse multiple documents in batch"""
    parser = DocumentParser()
    results = []
    
    for i, file_path in enumerate(file_paths):
        try:
            doc_type = document_types[i] if document_types and i < len(document_types) else None
            document = parser.parse_document(file_path, doc_type)
            
            if parser.validate_document(document):
                result = ProcessingResult(
                    document_id=document.id,
                    success=True,
                    processing_time=0.0  # Would be measured in actual implementation
                )
            else:
                result = ProcessingResult(
                    document_id=document.id,
                    success=False,
                    errors=["Document validation failed"]
                )
            
            results.append(result)
            
        except Exception as e:
            logger.error(f"Error processing {file_path}: {e}")
            result = ProcessingResult(
                document_id=str(uuid.uuid4()),
                success=False,
                errors=[str(e)]
            )
            results.append(result)
    
    return results 
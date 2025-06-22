"""
Text chunking module for Forensic Psychiatry RAG System
Handles document chunking with Portuguese language support
"""

import re
from typing import List, Dict, Any, Optional
from loguru import logger

from ..utils.models import Document, TextChunk, DocumentType
from ..utils.config import get_performance_config


class TextChunker:
    """Text chunking with Portuguese language and domain-specific support"""
    
    def __init__(self):
        self.config = get_performance_config()
        self.max_chunk_size = self.config.get('chunk_size', 1000)
        self.min_chunk_size = self.config.get('min_chunk_size', 250)  # Get from config, default to 250
        self.overlap_size = 50     # Overlap between chunks
        
        # Portuguese sentence patterns
        self.sentence_endings = r'[.!?]+'
        self.portuguese_sentence_endings = r'[.!?]+(?=\s*[A-ZÀÁÂÃÇÉÊÍÓÔÕÚÜ])'
        
        # Legal document patterns
        self.legal_section_patterns = [
            r'(?:^|\n)(?:CAPÍTULO|SEÇÃO|ARTIGO|PARÁGRAFO|INCISO)\s*[IVX\d]+[.:]?\s*',
            r'(?:^|\n)(?:I\s*[\.-]|II\s*[\.-]|III\s*[\.-]|IV\s*[\.-]|V\s*[\.-])',
            r'(?:^|\n)(?:a\)|b\)|c\)|d\)|e\)|f\)|g\)|h\)|i\)|j\))',
            r'(?:^|\n)(?:1\.|2\.|3\.|4\.|5\.|6\.|7\.|8\.|9\.)',
        ]
        
        # Medical document patterns
        self.medical_section_patterns = [
            r'(?:^|\n)(?:DIAGNÓSTICO|TRATAMENTO|MEDICAÇÃO|SINTOMAS|HISTÓRICO|EXAME|CONSULTA)',
            r'(?:^|\n)(?:Queixa Principal|História da Doença|Exame Físico|Plano Terapêutico)',
            r'(?:^|\n)(?:Medicamentos|Prescrições|Dosagem|Frequência)',
        ]
        
    def chunk_document(self, document: Document) -> List[TextChunk]:
        """Chunk a document based on its type and content"""
        content = document.content
        
        if not content or len(content.strip()) < self.min_chunk_size:
            # If content is too short, return as single chunk
            return [self._create_chunk(document.id, content, 0, 0, len(content))]
        
        # Choose chunking strategy based on document type
        if document.document_type == DocumentType.CONSULTATION_TRANSCRIPT:
            return self._chunk_consultation_transcript(document)
        elif document.document_type in [DocumentType.LEGAL_RECORD, DocumentType.COURT_DOCUMENT]:
            return self._chunk_legal_document(document)
        elif document.document_type == DocumentType.MEDICAL_RECORD:
            return self._chunk_medical_document(document)
        else:
            return self._chunk_generic_document(document)
    
    def _chunk_consultation_transcript(self, document: Document) -> List[TextChunk]:
        """Chunk consultation transcript by speaker turns"""
        content = document.content
        chunks = []
        chunk_index = 0
        
        # Split by speaker turns (assuming format: "Speaker: text")
        speaker_pattern = r'^([^:]+):\s*(.+)$'
        lines = content.split('\n')
        current_chunk = ""
        current_start = 0
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Check if line contains speaker information
            speaker_match = re.match(speaker_pattern, line, re.MULTILINE)
            
            if speaker_match:
                # If we have accumulated content, create a chunk
                if current_chunk and len(current_chunk) >= self.min_chunk_size:
                    chunks.append(self._create_chunk(
                        document.id, current_chunk, chunk_index, 
                        current_start, current_start + len(current_chunk)
                    ))
                    chunk_index += 1
                    current_chunk = ""
                
                # Start new chunk with speaker information
                current_chunk = line + "\n"
                current_start = content.find(line, current_start)
            
            else:
                # Add line to current chunk
                if current_chunk:
                    current_chunk += line + "\n"
                else:
                    current_chunk = line + "\n"
                    current_start = content.find(line, current_start)
            
            # Check if chunk is getting too large
            if len(current_chunk) > self.max_chunk_size:
                # Split at sentence boundary
                sentences = self._split_at_sentences(current_chunk)
                if len(sentences) > 1:
                    # Keep first sentence(s) in current chunk
                    first_part = sentences[0]
                    if len(first_part) >= self.min_chunk_size:
                        chunks.append(self._create_chunk(
                            document.id, first_part, chunk_index,
                            current_start, current_start + len(first_part)
                        ))
                        chunk_index += 1
                    
                    # Start new chunk with remaining content
                    remaining = "\n".join(sentences[1:])
                    current_chunk = remaining
                    current_start += len(first_part)
        
        # Add final chunk
        if current_chunk and len(current_chunk) >= self.min_chunk_size:
            chunks.append(self._create_chunk(
                document.id, current_chunk, chunk_index,
                current_start, current_start + len(current_chunk)
            ))
        
        return chunks
    
    def _chunk_legal_document(self, document: Document) -> List[TextChunk]:
        """Chunk legal document by sections and paragraphs, fallback to generic chunking if needed"""
        content = document.content
        chunks = []
        chunk_index = 0
        
        # Split by legal sections with position information
        sections_with_positions = self._split_legal_sections_with_positions(content)
        
        for section_text, start_pos, end_pos in sections_with_positions:
            if len(section_text) < self.min_chunk_size:
                continue
            
            if len(section_text) <= self.max_chunk_size:
                chunks.append(self._create_chunk(
                    document.id, section_text, chunk_index,
                    start_pos, end_pos
                ))
                chunk_index += 1
            else:
                sub_chunks = self._split_large_section_with_position(
                    section_text, document.id, chunk_index, start_pos
                )
                chunks.extend(sub_chunks)
                chunk_index += len(sub_chunks)
        
        # Fallback: if no chunks were created, use generic chunking
        if not chunks:
            logger.warning(f"No legal sections found for document {document.id}, falling back to generic chunking.")
            return self._chunk_generic_document(document)
        
        return chunks
    
    def _chunk_medical_document(self, document: Document) -> List[TextChunk]:
        """Chunk medical document by sections, fallback to generic chunking if needed"""
        content = document.content
        chunks = []
        chunk_index = 0
        
        # Split by medical sections with position information
        sections_with_positions = self._split_medical_sections_with_positions(content)
        
        for section_text, start_pos, end_pos in sections_with_positions:
            if len(section_text) < self.min_chunk_size:
                continue
            
            if len(section_text) <= self.max_chunk_size:
                chunks.append(self._create_chunk(
                    document.id, section_text, chunk_index,
                    start_pos, end_pos
                ))
                chunk_index += 1
            else:
                sub_chunks = self._split_large_section_with_position(
                    section_text, document.id, chunk_index, start_pos
                )
                chunks.extend(sub_chunks)
                chunk_index += len(sub_chunks)
        
        # Fallback: if no chunks were created, use generic chunking
        if not chunks:
            logger.warning(f"No medical sections found for document {document.id}, falling back to generic chunking.")
            return self._chunk_generic_document(document)
        
        return chunks
    
    def _chunk_generic_document(self, document: Document) -> List[TextChunk]:
        """Chunk generic document by sentences and paragraphs"""
        content = document.content
        chunks = []
        chunk_index = 0
        
        # Split by paragraphs first
        paragraphs = content.split('\n\n')
        current_chunk = ""
        current_start = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # If adding this paragraph would exceed max size, create current chunk
            if current_chunk and len(current_chunk + paragraph) > self.max_chunk_size:
                if len(current_chunk) >= self.min_chunk_size:
                    chunks.append(self._create_chunk(
                        document.id, current_chunk, chunk_index,
                        current_start, current_start + len(current_chunk)
                    ))
                    chunk_index += 1
                
                current_chunk = paragraph + "\n\n"
                current_start = content.find(paragraph, current_start)
            else:
                if current_chunk:
                    current_chunk += paragraph + "\n\n"
                else:
                    current_chunk = paragraph + "\n\n"
                    current_start = content.find(paragraph, current_start)
        
        # Add final chunk
        if current_chunk and len(current_chunk) >= self.min_chunk_size:
            chunks.append(self._create_chunk(
                document.id, current_chunk, chunk_index,
                current_start, current_start + len(current_chunk)
            ))
        
        return chunks
    
    def _split_legal_sections_with_positions(self, content: str) -> List[tuple]:
        """Split legal document into sections with position tracking"""
        sections = []
        current_section = ""
        current_start = 0
        position = 0
        
        lines = content.split('\n')
        
        for line in lines:
            line_with_newline = line + '\n'
            line = line.strip()
            
            if line:  # Only process non-empty lines
                # Check if line starts a new legal section
                is_section_start = any(re.match(pattern, line) for pattern in self.legal_section_patterns)
                
                if is_section_start and current_section:
                    # Finalize current section
                    section_text = current_section.strip()
                    if len(section_text) >= self.min_chunk_size:
                        sections.append((section_text, current_start, position))
                    
                    # Start new section
                    current_section = line + "\n"
                    current_start = position
                else:
                    # Add line to current section
                    if not current_section:
                        current_start = position
                    current_section += line + "\n"
            
            # Update position by the actual line length including newline
            position += len(line_with_newline)
        
        # Add final section
        if current_section:
            section_text = current_section.strip()
            if len(section_text) >= self.min_chunk_size:
                sections.append((section_text, current_start, position))
        
        return sections
    
    def _split_medical_sections_with_positions(self, content: str) -> List[tuple]:
        """Split medical document into sections with position tracking"""
        sections = []
        current_section = ""
        current_start = 0
        position = 0
        
        lines = content.split('\n')
        
        for line in lines:
            line_with_newline = line + '\n'
            line = line.strip()
            
            if line:  # Only process non-empty lines
                # Check if line starts a new medical section
                is_section_start = any(re.match(pattern, line) for pattern in self.medical_section_patterns)
                
                if is_section_start and current_section:
                    # Finalize current section
                    section_text = current_section.strip()
                    if len(section_text) >= self.min_chunk_size:
                        sections.append((section_text, current_start, position))
                    
                    # Start new section
                    current_section = line + "\n"
                    current_start = position
                else:
                    # Add line to current section
                    if not current_section:
                        current_start = position
                    current_section += line + "\n"
            
            # Update position by the actual line length including newline
            position += len(line_with_newline)
        
        # Add final section
        if current_section:
            section_text = current_section.strip()
            if len(section_text) >= self.min_chunk_size:
                sections.append((section_text, current_start, position))
        
        return sections
    
    def _split_large_section_with_position(self, section: str, document_id: str, 
                                         start_chunk_index: int, section_start_pos: int) -> List[TextChunk]:
        """Split a large section into smaller chunks with correct absolute positions"""
        chunks = []
        chunk_index = start_chunk_index
        
        # Split by sentences first
        sentences = self._split_at_sentences(section)
        current_chunk = ""
        current_start = 0
        position = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # If adding this sentence would exceed max size, create current chunk
            if current_chunk and len(current_chunk + sentence) > self.max_chunk_size:
                if len(current_chunk) >= self.min_chunk_size:
                    chunks.append(self._create_chunk(
                        document_id, current_chunk, chunk_index,
                        section_start_pos + current_start, 
                        section_start_pos + current_start + len(current_chunk)
                    ))
                    chunk_index += 1
                
                # Start new chunk
                current_chunk = sentence + " "
                current_start = position
            else:
                if not current_chunk:
                    current_start = position
                    current_chunk = sentence + " "
                else:
                    current_chunk += sentence + " "
            
            # Update position tracking
            position += len(sentence) + 1  # +1 for space
        
        # Add final chunk
        if current_chunk and len(current_chunk) >= self.min_chunk_size:
            chunks.append(self._create_chunk(
                document_id, current_chunk, chunk_index,
                section_start_pos + current_start,
                section_start_pos + current_start + len(current_chunk)
            ))
        
        return chunks
    
    def _split_at_sentences(self, text: str) -> List[str]:
        """Split text at sentence boundaries for Portuguese"""
        # Use Portuguese sentence ending pattern
        sentences = re.split(self.portuguese_sentence_endings, text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _create_chunk(self, document_id: str, content: str, chunk_index: int, 
                     start_char: int, end_char: int) -> TextChunk:
        """Create a text chunk with metadata"""
        chunk_id = f"{document_id}_chunk_{chunk_index}"
        
        return TextChunk(
            id=chunk_id,
            document_id=document_id,
            content=content.strip(),
            chunk_index=chunk_index,
            start_char=start_char,
            end_char=end_char,
            metadata={
                'chunk_size': len(content),
                'chunk_type': 'text',
                'language': 'pt-BR'
            }
        )
    
    def get_chunk_statistics(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """Get statistics about the chunks"""
        if not chunks:
            return {}
        
        chunk_sizes = [len(chunk.content) for chunk in chunks]
        
        return {
            'total_chunks': len(chunks),
            'average_chunk_size': sum(chunk_sizes) / len(chunk_sizes),
            'min_chunk_size': min(chunk_sizes),
            'max_chunk_size': max(chunk_sizes),
            'total_content_length': sum(chunk_sizes)
        }


# Utility function for batch chunking
def chunk_documents_batch(documents: List[Document]) -> Dict[str, List[TextChunk]]:
    """Chunk multiple documents in batch"""
    chunker = TextChunker()
    results = {}
    
    for document in documents:
        try:
            chunks = chunker.chunk_document(document)
            results[document.id] = chunks
            
            # Log statistics
            stats = chunker.get_chunk_statistics(chunks)
            logger.info(f"Document {document.id} chunked into {stats['total_chunks']} chunks")
            
        except Exception as e:
            logger.error(f"Error chunking document {document.id}: {e}")
            results[document.id] = []
    
    return results 
#!/usr/bin/env python3
"""
Transcription-LightRAG Adapter
Bridges the existing transcription ecosystem with LightRAG for forensic psychiatry workflows
Handles conversion from Whisper+PyAnnote+BioBERT output to LightRAG format
"""

import json
import os
import sys
import csv
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from datetime import datetime
from dataclasses import dataclass, asdict
import pandas as pd
import re

# Add project modules to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.lightrag_integration.lightrag_manager import LightRAGManager
from src.lightrag_integration.forensic_rag_pipeline import ForensicRAGPipeline

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TranscriptionSegment:
    """Individual transcript segment with speaker and timing"""
    start_time: float
    end_time: float
    speaker: str
    text: str
    duration: float
    confidence: Optional[float] = None
    
    def to_dict(self) -> Dict:
        return asdict(self)

@dataclass
class SpeakerProfile:
    """Profile information for identified speakers"""
    speaker_id: str
    role: str  # 'doctor', 'patient', 'observer', 'unknown'
    total_duration: float
    segment_count: int
    key_topics: List[str]
    
    def to_dict(self) -> Dict:
        return asdict(self)

@dataclass
class ConsultationMetadata:
    """Metadata about the consultation session"""
    session_id: str
    date: datetime
    duration: float
    speakers: List[SpeakerProfile]
    consultation_type: str  # 'initial', 'follow_up', 'assessment'
    medical_topics: List[str]
    file_paths: Dict[str, str]
    
    def to_dict(self) -> Dict:
        data = asdict(self)
        data['date'] = self.date.isoformat()
        return data

class TranscriptionLightRAGAdapter:
    """
    Adapter that converts transcription system output to LightRAG format
    Bridges Whisper+PyAnnote+BioBERT ecosystem with LightRAG
    """
    
    def __init__(self, 
                 lightrag_manager: Optional[LightRAGManager],
                 forensic_pipeline: ForensicRAGPipeline,
                 medical_keywords_path: Optional[str] = None):
        """
        Initialize the adapter
        
        Args:
            lightrag_manager: LightRAG manager instance (optional)
            forensic_pipeline: Forensic RAG pipeline instance
            medical_keywords_path: Path to medical keywords file
        """
        self.lightrag_manager = lightrag_manager
        self.forensic_pipeline = forensic_pipeline
        
        # Load medical keywords for topic extraction
        self.medical_keywords = self._load_medical_keywords(medical_keywords_path)
        
        # Speaker role detection patterns
        self.speaker_patterns = {
            'doctor': [
                r'doutor|doutora|médico|médica|dr\.|dra\.',
                r'perícia|perito|avaliação|diagnóstico',
                r'qual.*problema|como.*sente|quando.*começou',
                r'tratamento|medicamento|remédio|dose'
            ],
            'patient': [
                r'eu.*escuto|eu.*ouço|eu.*vejo',
                r'minha.*mãe|meu.*pai|minha.*família',
                r'desde.*pequeno|desde.*anos|quando.*era',
                r'agredi|briga|polícia|problema'
            ],
            'observer': [
                r'termo.*consentimento|pesquisa|estudo',
                r'resolução.*número|conselho.*nacional',
                r'pode.*prosseguir|obrigad'
            ]
        }
        
        logger.info("TranscriptionLightRAGAdapter initialized")
    
    def _load_medical_keywords(self, keywords_path: Optional[str] = None) -> List[str]:
        """Load medical keywords for topic extraction"""
        default_keywords = [
            # Mental health terms
            'esquizofrenia', 'psicose', 'alucinação', 'delírio', 'paranoia',
            'depressão', 'ansiedade', 'bipolar', 'transtorno', 'sintoma',
            'vozes', 'vulto', 'perseguição', 'observado',
            
            # Medications
            'risperidona', 'haloperidol', 'clozapina', 'olanzapina',
            'antipsicótico', 'remédio', 'medicamento', 'dose', 'comprimido', 'injeção',
            
            # Substances
            'álcool', 'bebida', 'cigarro', 'maconha', 'droga', 'vício',
            'baseado', 'cerveja', 'cachaca',
            
            # Legal/forensic terms
            'caps', 'perícia', 'juiz', 'polícia', 'agressão', 'violência',
            'tratamento obrigatório', 'medida de segurança',
            
            # Assessment terms
            'hcr-20', 'risco', 'violência', 'reincidência', 'periculosidade'
        ]
        
        if keywords_path and os.path.exists(keywords_path):
            try:
                with open(keywords_path, 'r', encoding='utf-8') as f:
                    additional_keywords = [line.strip() for line in f if line.strip()]
                default_keywords.extend(additional_keywords)
            except Exception as e:
                logger.warning(f"Could not load keywords from {keywords_path}: {e}")
        
        return default_keywords
    
    def load_transcription_results(self, results_dir: str) -> Dict[str, Any]:
        """
        Load all transcription result files from a directory
        
        Args:
            results_dir: Directory containing transcription outputs
            
        Returns:
            Dictionary with parsed transcription data
        """
        results_path = Path(results_dir)
        if not results_path.exists():
            raise FileNotFoundError(f"Results directory not found: {results_dir}")
        
        # Find the base filename (assuming all files have same base name)
        json_files = list(results_path.glob("*.json"))
        if not json_files:
            raise FileNotFoundError(f"No JSON files found in {results_dir}")
        
        base_name = json_files[0].stem
        
        file_paths = {
            'json': str(results_path / f"{base_name}.json"),
            'transcript': str(results_path / f"{base_name}_transcript.txt"),
            'speakers': str(results_path / f"{base_name}_speakers.txt"),
            'aligned': str(results_path / f"{base_name}_aligned.txt"),
            'csv': str(results_path / f"{base_name}_aligned.csv"),
            'rttm': str(results_path / f"{base_name}_diarization.rttm")
        }
        
        # Load main JSON result
        with open(file_paths['json'], 'r', encoding='utf-8') as f:
            whisper_result = json.load(f)
        
        # Load aligned CSV for structured data
        aligned_segments = []
        if os.path.exists(file_paths['csv']):
            df = pd.read_csv(file_paths['csv'])
            for _, row in df.iterrows():
                segment = TranscriptionSegment(
                    start_time=float(row['Início'].replace('s', '')),
                    end_time=float(row['Fim'].replace('s', '')),
                    speaker=row['Falante'],
                    text=row['Texto'],
                    duration=float(row['Duração'].replace('s', ''))
                )
                aligned_segments.append(segment)
        
        return {
            'whisper_result': whisper_result,
            'aligned_segments': aligned_segments,
            'file_paths': file_paths,
            'base_name': base_name
        }
    
    def identify_speaker_roles(self, segments: List[TranscriptionSegment]) -> Dict[str, SpeakerProfile]:
        """
        Identify roles of speakers based on speech patterns
        
        Args:
            segments: List of transcription segments
            
        Returns:
            Dictionary mapping speaker IDs to profiles
        """
        speaker_data = {}
        
        # Collect data for each speaker
        for segment in segments:
            speaker_id = segment.speaker
            if speaker_id not in speaker_data:
                speaker_data[speaker_id] = {
                    'texts': [],
                    'total_duration': 0.0,
                    'segment_count': 0
                }
            
            speaker_data[speaker_id]['texts'].append(segment.text.lower())
            speaker_data[speaker_id]['total_duration'] += segment.duration
            speaker_data[speaker_id]['segment_count'] += 1
        
        # Analyze patterns to identify roles
        speaker_profiles = {}
        for speaker_id, data in speaker_data.items():
            combined_text = ' '.join(data['texts'])
            role_scores = {'doctor': 0, 'patient': 0, 'observer': 0}
            
            # Score based on pattern matching
            for role, patterns in self.speaker_patterns.items():
                for pattern in patterns:
                    matches = len(re.findall(pattern, combined_text, re.IGNORECASE))
                    role_scores[role] += matches
            
            # Determine role based on highest score
            if all(score == 0 for score in role_scores.values()):
                role = 'unknown'
            else:
                role = max(role_scores, key=role_scores.get)
            
            # Extract key topics
            key_topics = self._extract_topics_from_text(combined_text)
            
            speaker_profiles[speaker_id] = SpeakerProfile(
                speaker_id=speaker_id,
                role=role,
                total_duration=data['total_duration'],
                segment_count=data['segment_count'],
                key_topics=key_topics
            )
        
        logger.info(f"Identified speaker roles: {[(k, v.role) for k, v in speaker_profiles.items()]}")
        return speaker_profiles
    
    def _extract_topics_from_text(self, text: str) -> List[str]:
        """Extract medical topics from text using keyword matching"""
        topics = []
        text_lower = text.lower()
        
        for keyword in self.medical_keywords:
            if keyword.lower() in text_lower:
                topics.append(keyword)
        
        return list(set(topics))  # Remove duplicates
    
    def create_lightrag_documents(self, 
                                segments: List[TranscriptionSegment],
                                speaker_profiles: Dict[str, SpeakerProfile],
                                metadata: ConsultationMetadata) -> List[Dict[str, Any]]:
        """
        Create LightRAG-compatible documents from transcription segments
        
        Args:
            segments: List of transcription segments
            speaker_profiles: Speaker profile information
            metadata: Consultation metadata
            
        Returns:
            List of documents for LightRAG ingestion
        """
        documents = []
        
        # Group segments by topic/time windows for coherent documents
        grouped_segments = self._group_segments_by_topic(segments, speaker_profiles)
        
        for group_id, group_segments in grouped_segments.items():
            # Create document content
            content_parts = []
            content_parts.append(f"CONSULTA PSIQUIÁTRICA FORENSE - {metadata.date.strftime('%Y-%m-%d')}")
            content_parts.append(f"Sessão: {metadata.session_id}")
            content_parts.append(f"Tipo: {metadata.consultation_type}")
            content_parts.append("")
            
            # Add participant information
            content_parts.append("PARTICIPANTES:")
            for speaker_id, profile in speaker_profiles.items():
                content_parts.append(f"- {speaker_id}: {profile.role.title()}")
            content_parts.append("")
            
            # Add dialogue content
            content_parts.append(f"SEGMENTO {group_id}:")
            content_parts.append("-" * 40)
            
            current_speaker = None
            for segment in group_segments:
                profile = speaker_profiles.get(segment.speaker, None)
                role = profile.role.title() if profile else "Desconhecido"
                
                if segment.speaker != current_speaker:
                    content_parts.append(f"\n{role} ({segment.speaker}):")
                    current_speaker = segment.speaker
                
                timestamp = f"[{segment.start_time:.1f}s]"
                content_parts.append(f"{timestamp} {segment.text}")
            
            # Extract medical entities and topics for this group
            group_text = " ".join([seg.text for seg in group_segments])
            topics = self._extract_topics_from_text(group_text)
            
            # Create LightRAG document
            document = {
                'id': f"{metadata.session_id}_segment_{group_id}",
                'content': "\n".join(content_parts),
                'metadata': {
                    'session_id': metadata.session_id,
                    'segment_group': group_id,
                    'consultation_type': metadata.consultation_type,
                    'date': metadata.date.isoformat(),
                    'speakers': [seg.speaker for seg in group_segments],
                    'start_time': min(seg.start_time for seg in group_segments),
                    'end_time': max(seg.end_time for seg in group_segments),
                    'duration': sum(seg.duration for seg in group_segments),
                    'medical_topics': topics,
                    'participant_roles': {seg.speaker: speaker_profiles.get(seg.speaker, {}).role 
                                        for seg in group_segments},
                    'source': 'transcription',
                    'language': 'pt'
                }
            }
            
            documents.append(document)
        
        logger.info(f"Created {len(documents)} LightRAG documents from transcription")
        return documents
    
    def _group_segments_by_topic(self, 
                                segments: List[TranscriptionSegment], 
                                speaker_profiles: Dict[str, SpeakerProfile]) -> Dict[int, List[TranscriptionSegment]]:
        """
        Group segments into coherent topic-based chunks for document creation
        """
        groups = {}
        current_group = 0
        current_group_segments = []
        
        # Simple grouping by time windows and speaker changes
        time_window = 120.0  # 2 minutes
        min_segments_per_group = 5
        
        last_time = 0
        for segment in segments:
            # Start new group if time gap is too large or group is getting too big
            if (segment.start_time - last_time > time_window or 
                len(current_group_segments) > 20):
                
                if len(current_group_segments) >= min_segments_per_group:
                    groups[current_group] = current_group_segments.copy()
                    current_group += 1
                    current_group_segments = []
            
            current_group_segments.append(segment)
            last_time = segment.end_time
        
        # Add final group
        if current_group_segments:
            groups[current_group] = current_group_segments
        
        return groups
    
    async def process_transcription_to_lightrag(self, 
                                        results_dir: str,
                                        patient_id: str,
                                        consultation_type: str = "assessment") -> ConsultationMetadata:
        """
        Complete pipeline: Load transcription results and convert to LightRAG format
        
        Args:
            results_dir: Directory with transcription results
            patient_id: Patient identifier
            consultation_type: Type of consultation
            
        Returns:
            Consultation metadata
        """
        logger.info(f"Processing transcription results from {results_dir}")
        
        # 1. Load transcription results
        transcription_data = self.load_transcription_results(results_dir)
        
        # 2. Identify speaker roles
        speaker_profiles = self.identify_speaker_roles(transcription_data['aligned_segments'])
        
        # 3. Create consultation metadata
        session_id = f"{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        metadata = ConsultationMetadata(
            session_id=session_id,
            date=datetime.now(),
            duration=transcription_data['whisper_result'].get('duration', 0),
            speakers=list(speaker_profiles.values()),
            consultation_type=consultation_type,
            medical_topics=self._extract_topics_from_text(transcription_data['whisper_result']['text']),
            file_paths=transcription_data['file_paths']
        )
        
        # 4. Create LightRAG documents
        documents = self.create_lightrag_documents(
            transcription_data['aligned_segments'],
            speaker_profiles, 
            metadata
        )
        
        # 5. Create patient instance if it doesn't exist
        try:
            existing_patient = await self.forensic_pipeline.get_patient_rag(patient_id)
            if not existing_patient:
                logger.info(f"Creating patient instance for {patient_id}")
                await self.forensic_pipeline.create_patient_instance(
                    patient_identifier=patient_id,
                    patient_name=f"Patient_{patient_id}",
                    initial_documents=None
                )
        except Exception as e:
            logger.warning(f"Could not check/create patient instance: {e}")
        
        # 6. Ingest documents into LightRAG
        for doc in documents:
            try:
                # Create Document object for the pipeline
                from src.utils.models import Document, DocumentType
                doc_obj = Document(
                    id=doc['id'],
                    document_type=DocumentType.CONSULTATION_TRANSCRIPT,
                    content=doc['content'],
                    source=f"transcription_{patient_id}",
                    date=metadata.date,
                    metadata=doc['metadata']
                )
                
                # Add to patient-specific RAG pipeline
                await self.forensic_pipeline.add_patient_documents(
                    patient_id=patient_id,
                    documents=[doc_obj]
                )
                logger.info(f"Added document {doc['id']} to patient RAG pipeline")
                
            except Exception as e:
                logger.error(f"Failed to add document {doc['id']}: {e}")
        
        logger.info(f"Successfully processed consultation {session_id}")
        return metadata
    
    async def generate_consultation_summary(self, 
                                    metadata: ConsultationMetadata,
                                    focus_areas: List[str] = None) -> str:
        """
        Generate a structured summary of the consultation for reporting
        
        Args:
            metadata: Consultation metadata
            focus_areas: Specific areas to focus on (e.g., ['risk_assessment', 'substance_use'])
            
        Returns:
            Formatted consultation summary
        """
        if focus_areas is None:
            focus_areas = ['mental_health', 'substance_use', 'violence_history', 'treatment_compliance']
        
        # Query patient-specific RAG for focused information
        # Extract patient ID from session_id (format: PATIENT_ID_TIMESTAMP)
        patient_id_parts = metadata.session_id.split('_')
        if len(patient_id_parts) >= 2:
            # For EDUARDO_TEST_20250624_183131, take first two parts: EDUARDO_TEST
            patient_id = '_'.join(patient_id_parts[:2])
        else:
            patient_id = patient_id_parts[0]
        
        summary_parts = []
        summary_parts.append(f"RESUMO DA CONSULTA PSIQUIÁTRICA FORENSE")
        summary_parts.append("=" * 50)
        summary_parts.append(f"Sessão: {metadata.session_id}")
        summary_parts.append(f"Data: {metadata.date.strftime('%d/%m/%Y %H:%M')}")
        summary_parts.append(f"Duração: {metadata.duration/60:.1f} minutos")
        summary_parts.append(f"Tipo: {metadata.consultation_type.title()}")
        summary_parts.append("")
        
        # Participants summary
        summary_parts.append("PARTICIPANTES:")
        for speaker in metadata.speakers:
            summary_parts.append(f"- {speaker.speaker_id}: {speaker.role.title()} "
                                f"({speaker.segment_count} intervenções, "
                                f"{speaker.total_duration/60:.1f} min)")
        summary_parts.append("")
        
        # Medical topics identified
        summary_parts.append("TÓPICOS MÉDICOS IDENTIFICADOS:")
        for topic in metadata.medical_topics:
            summary_parts.append(f"- {topic}")
        summary_parts.append("")
        
        # Query RAG for specific focus areas
        for focus_area in focus_areas:
            try:
                query = self._get_focus_area_query(focus_area)
                rag_response = await self.forensic_pipeline.query_patient_rag(
                    patient_id=patient_id,
                    query=query,
                    mode="hybrid"
                )
                
                summary_parts.append(f"{focus_area.upper().replace('_', ' ')}:")
                summary_parts.append(rag_response.get('result', 'No information available'))
                summary_parts.append("")
                
            except Exception as e:
                logger.error(f"Failed to generate summary for {focus_area}: {e}")
        
        return "\n".join(summary_parts)
    
    def _get_focus_area_query(self, focus_area: str) -> str:
        """Generate appropriate queries for different focus areas"""
        queries = {
            'mental_health': "Quais são os sintomas psiquiátricos e diagnósticos mencionados na consulta?",
            'substance_use': "Qual é o histórico de uso de álcool, drogas e outras substâncias?",
            'violence_history': "Qual é o histórico de violência e agressões mencionado?",
            'treatment_compliance': "Como está a adesão ao tratamento e uso de medicamentos?",
            'risk_assessment': "Quais são os fatores de risco identificados para violência futura?",
            'social_support': "Qual é a rede de apoio social e familiar do paciente?",
            'legal_status': "Qual é a situação legal e judicial mencionada?"
        }
        
        return queries.get(focus_area, f"Resuma as informações sobre {focus_area}")

async def create_transcription_adapter(config_path: str = None) -> TranscriptionLightRAGAdapter:
    """
    Factory function to create a configured TranscriptionLightRAGAdapter
    
    Args:
        config_path: Optional path to configuration file
        
    Returns:
        Configured adapter instance
    """
    # Initialize ForensicRAGPipeline with patient instances enabled
    forensic_pipeline = ForensicRAGPipeline(
        working_dir="./data/lightrag",
        llm_model="gemma3:27b",
        embedding_model="nomic-embed-text",
        enable_patient_instances=True
    )
    
    # Initialize the pipeline asynchronously
    await forensic_pipeline.initialize_async()
    
    # Create adapter
    adapter = TranscriptionLightRAGAdapter(
        lightrag_manager=None,  # We use the forensic pipeline directly
        forensic_pipeline=forensic_pipeline
    )
    
    return adapter

# Example usage functions
async def process_consultation_video(video_results_dir: str, 
                             patient_id: str,
                             consultation_type: str = "assessment") -> str:
    """
    End-to-end processing of consultation video transcription
    
    Args:
        video_results_dir: Directory containing transcription results
        patient_id: Patient identifier
        consultation_type: Type of consultation
        
    Returns:
        Consultation summary
    """
    # Create adapter
    adapter = await create_transcription_adapter()
    
    # Process transcription
    metadata = await adapter.process_transcription_to_lightrag(
        video_results_dir, patient_id, consultation_type
    )
    
    # Generate summary
    summary = await adapter.generate_consultation_summary(metadata)
    
    return summary

if __name__ == "__main__":
    import asyncio
    
    async def main():
        # Test with the transcription results we just generated
        test_results_dir = "./data/test_transcription_output"
        test_patient_id = "EDUARDO_TEST"
        
        try:
            summary = await process_consultation_video(
                video_results_dir=test_results_dir,
                patient_id=test_patient_id,
                consultation_type="forensic_assessment"
            )
            
            print("CONSULTATION PROCESSING COMPLETED!")
            print("=" * 50)
            print(summary)
            
        except Exception as e:
            print(f"Error processing consultation: {e}")
            import traceback
            traceback.print_exc()
    
    asyncio.run(main()) 
#!/usr/bin/env python3
"""
Integrated Forensic Psychiatry System
Combines prepopulated PubMed RAG with patient-specific pipelines for Brazilian forensic psychiatry
Follows LGPD compliance and supports complete workflow from pre-consultation to final report
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from dataclasses import dataclass
from cryptography.fernet import Fernet
import uuid
import os
import sys

# Add project modules to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.lightrag_integration.forensic_rag_pipeline import ForensicRAGPipeline
from src.lightrag_integration.medical_knowledge_pipeline import MedicalKnowledgePipeline
from src.utils.config import load_config
from src.utils.gpu_memory_manager import GPUMemoryManager

logger = logging.getLogger(__name__)

@dataclass
class PatientSession:
    """Patient session data structure with LGPD compliance"""
    session_id: str
    created_at: datetime
    patient_data: Dict[str, Any]
    pre_consultation_report: Optional[str] = None
    video_transcript: Optional[str] = None
    final_report: Optional[str] = None
    hcr20_assessment: Optional[Dict] = None
    encrypted: bool = False
    retention_expiry: Optional[datetime] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for storage"""
        return {
            "session_id": self.session_id,
            "created_at": self.created_at.isoformat(),
            "patient_data": self.patient_data,
            "pre_consultation_report": self.pre_consultation_report,
            "video_transcript": self.video_transcript,
            "final_report": self.final_report,
            "hcr20_assessment": self.hcr20_assessment,
            "encrypted": self.encrypted,
            "retention_expiry": self.retention_expiry.isoformat() if self.retention_expiry else None
        }


class LGPDComplianceManager:
    """Manages data protection compliance according to Brazilian LGPD"""
    
    def __init__(self, encryption_key_path: str = "./config/encryption_key.key"):
        self.encryption_key_path = Path(encryption_key_path)
        self.encryption_key_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_encryption_key()
        
    def _ensure_encryption_key(self):
        """Ensure encryption key exists"""
        if not self.encryption_key_path.exists():
            key = Fernet.generate_key()
            with open(self.encryption_key_path, 'wb') as f:
                f.write(key)
            logger.info("Generated new LGPD encryption key")
        
    def get_cipher(self) -> Fernet:
        """Get encryption cipher"""
        with open(self.encryption_key_path, 'rb') as f:
            key = f.read()
        return Fernet(key)
    
    def encrypt_patient_data(self, data: Dict) -> str:
        """Encrypt patient data for LGPD compliance"""
        cipher = self.get_cipher()
        serialized_data = json.dumps(data, ensure_ascii=False).encode('utf-8')
        encrypted_data = cipher.encrypt(serialized_data)
        return encrypted_data.decode('utf-8')
    
    def decrypt_patient_data(self, encrypted_data: str) -> Dict:
        """Decrypt patient data"""
        cipher = self.get_cipher()
        decrypted_data = cipher.decrypt(encrypted_data.encode('utf-8'))
        return json.loads(decrypted_data.decode('utf-8'))
    
    def calculate_retention_expiry(self, created_at: datetime) -> datetime:
        """Calculate data retention expiry (7 years for medical records)"""
        return created_at + timedelta(days=2555)  # 7 years
    
    def should_purge_data(self, session: PatientSession) -> bool:
        """Check if data should be purged according to LGPD"""
        if session.retention_expiry and datetime.now() > session.retention_expiry:
            return True
        return False


class AudioProcessingManager:
    """Manages video transcription and speaker diarization"""
    
    def __init__(self):
        self.whisper_model = None
        self.diarization_pipeline = None
        
    async def initialize_audio_processing(self):
        """Initialize audio processing components"""
        try:
            # Import audio processing modules
            import whisper
            from pyannote.audio import Pipeline
            
            # Load Whisper model for Brazilian Portuguese
            logger.info("Loading Whisper model for Portuguese transcription...")
            self.whisper_model = whisper.load_model("large-v3")
            
            # Load speaker diarization pipeline
            logger.info("Loading speaker diarization pipeline...")
            self.diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token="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"
            )
            
            logger.info("Audio processing components initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize audio processing: {e}")
            raise
    
    async def process_consultation_video(self, video_path: str) -> Dict[str, Any]:
        """Process consultation video for transcription and diarization"""
        try:
            if not self.whisper_model or not self.diarization_pipeline:
                await self.initialize_audio_processing()
            
            # Convert video to audio if needed
            audio_path = await self._convert_to_audio(video_path)
            
            # Transcribe audio in Portuguese
            logger.info("Transcribing consultation video...")
            transcript_result = self.whisper_model.transcribe(
                audio_path, 
                language="pt",
                fp16=False,
                verbose=True
            )
            
            # Perform speaker diarization
            logger.info("Performing speaker diarization...")
            diarization = self.diarization_pipeline(audio_path)
            
            # Align transcription with speaker segments
            aligned_transcript = self._align_transcript_with_speakers(
                transcript_result['segments'], 
                diarization
            )
            
            return {
                "transcript": transcript_result['text'],
                "segments": transcript_result['segments'],
                "aligned_transcript": aligned_transcript,
                "speakers_detected": len(set([seg['speaker'] for seg in aligned_transcript])),
                "duration": transcript_result.get('duration', 0)
            }
            
        except Exception as e:
            logger.error(f"Failed to process consultation video: {e}")
            raise
    
    async def _convert_to_audio(self, video_path: str) -> str:
        """Convert video to audio format using ffmpeg"""
        import subprocess
        
        audio_path = video_path.replace('.mp4', '.wav').replace('.mkv', '.wav')
        
        cmd = [
            'ffmpeg', '-y', '-i', video_path,
            '-ar', '16000', '-ac', '1', audio_path
        ]
        
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return audio_path
    
    def _align_transcript_with_speakers(self, segments: List[Dict], diarization) -> List[Dict]:
        """Align Whisper transcript segments with speaker diarization"""
        aligned_segments = []
        
        for segment in segments:
            # Find overlapping speaker for this segment
            segment_start = segment['start']
            segment_end = segment['end']
            
            # Find the most overlapping speaker
            best_speaker = "SPEAKER_UNKNOWN"
            max_overlap = 0
            
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                overlap_start = max(segment_start, turn.start)
                overlap_end = min(segment_end, turn.end)
                overlap_duration = max(0, overlap_end - overlap_start)
                
                if overlap_duration > max_overlap:
                    max_overlap = overlap_duration
                    best_speaker = speaker
            
            aligned_segments.append({
                "start": segment_start,
                "end": segment_end,
                "text": segment['text'],
                "speaker": best_speaker,
                "confidence": segment.get('confidence', 0.0)
            })
        
        return aligned_segments


class HCR20AssessmentManager:
    """Manages HCR-20 risk assessment questionnaire processing"""
    
    def __init__(self):
        self.hcr20_domains = {
            "historical": [
                "H1 - Violência prévia",
                "H2 - Idade no primeiro incidente violento",
                "H3 - Instabilidade de relacionamentos",
                "H4 - Problemas de emprego",
                "H5 - Problemas com uso de substâncias",
                "H6 - Doença mental maior",
                "H7 - Psicopatia",
                "H8 - Inadaptação escolar precoce",
                "H9 - Transtorno de personalidade",
                "H10 - Supervisão anterior falhou"
            ],
            "clinical": [
                "C1 - Falta de insight",
                "C2 - Atitudes negativas",
                "C3 - Sintomas de doença mental maior ativa",
                "C4 - Impulsividade",
                "C5 - Não responsivo ao tratamento"
            ],
            "risk_management": [
                "R1 - Planos sem viabilidade",
                "R2 - Exposição a desestabilizadores",
                "R3 - Falta de apoio pessoal",
                "R4 - Não conformidade com remediação",
                "R5 - Estresse"
            ]
        }
    
    def generate_hcr20_questions(self) -> Dict[str, List[str]]:
        """Generate HCR-20 assessment questions in Portuguese"""
        return {
            "historical": [
                f"Avalie o item {item} com base no histórico do paciente" 
                for item in self.hcr20_domains["historical"]
            ],
            "clinical": [
                f"Avalie o item {item} com base na apresentação clínica atual" 
                for item in self.hcr20_domains["clinical"]
            ],
            "risk_management": [
                f"Avalie o item {item} considerando o manejo de risco futuro" 
                for item in self.hcr20_domains["risk_management"]
            ]
        }
    
    async def analyze_for_hcr20(self, 
                               patient_data: Dict, 
                               consultation_transcript: str,
                               medical_rag: MedicalKnowledgePipeline) -> Dict[str, Any]:
        """Analyze patient data and consultation for HCR-20 relevant information"""
        
        analysis_prompts = {
            "historical_analysis": f"""
            Com base nos dados do paciente e na consulta, analise os fatores históricos do HCR-20:
            
            Dados do paciente: {json.dumps(patient_data, ensure_ascii=False, indent=2)}
            
            Transcrição da consulta: {consultation_transcript[:2000]}...
            
            Analise especificamente:
            - Histórico de violência prévia
            - Problemas de relacionamento e emprego
            - Uso de substâncias
            - Histórico de doença mental
            - Adaptação social precoce
            
            Forneça uma análise estruturada para cada item histórico do HCR-20.
            """,
            
            "clinical_analysis": f"""
            Com base na consulta realizada, analise os fatores clínicos atuais do HCR-20:
            
            Transcrição da consulta: {consultation_transcript}
            
            Analise especificamente:
            - Nível de insight do paciente
            - Atitudes em relação ao tratamento
            - Sintomas ativos de doença mental
            - Impulsividade observada
            - Responsividade ao tratamento
            
            Forneça uma avaliação clínica estruturada para cada item clínico do HCR-20.
            """,
            
            "risk_management_analysis": f"""
            Com base em todos os dados disponíveis, analise os fatores de manejo de risco do HCR-20:
            
            Dados do paciente: {json.dumps(patient_data, ensure_ascii=False, indent=2)}
            Transcrição da consulta: {consultation_transcript[:1000]}...
            
            Analise especificamente:
            - Viabilidade de planos futuros
            - Fatores desestabilizadores no ambiente
            - Rede de apoio disponível
            - Compliance com tratamento
            - Fatores de estresse identificados
            
            Forneça recomendações de manejo de risco estruturadas.
            """
        }
        
        hcr20_analysis = {}
        
        for domain, prompt in analysis_prompts.items():
            try:
                response = await medical_rag.query_medical_knowledge(prompt, mode="hybrid")
                hcr20_analysis[domain] = response
            except Exception as e:
                logger.error(f"Failed to analyze {domain}: {e}")
                hcr20_analysis[domain] = f"Erro na análise: {e}"
        
        return hcr20_analysis


class IntegratedForensicSystem:
    """Main integrated forensic psychiatry system"""
    
    def __init__(self, config_path: str = "./config/config.yaml"):
        self.config = load_config(config_path)
        self.gpu_manager = GPUMemoryManager()
        
        # Core components
        self.medical_knowledge_rag = None  # General medical knowledge (prepopulated)
        self.patient_rag_instances = {}    # Patient-specific RAG instances
        
        # Managers
        self.lgpd_manager = LGPDComplianceManager()
        self.audio_manager = AudioProcessingManager()
        self.hcr20_manager = HCR20AssessmentManager()
        
        # Session storage
        self.active_sessions = {}
        self.session_storage_dir = Path("./data/patient_sessions")
        self.session_storage_dir.mkdir(parents=True, exist_ok=True)
        
    async def initialize_system(self):
        """Initialize the complete integrated system"""
        logger.info("🚀 Initializing Integrated Forensic Psychiatry System")
        
        # Optimize GPU memory
        optimization_results = self.gpu_manager.optimize_for_lightrag()
        logger.info(f"GPU optimization: {optimization_results}")
        
        # Initialize general medical knowledge RAG (prepopulated)
        logger.info("🏥 Initializing general medical knowledge pipeline...")
        self.medical_knowledge_rag = MedicalKnowledgePipeline(
            working_dir="./data/lightrag/medical_knowledge",
            llm_model=self.config['ollama']['models']['llm'],
            embedding_model=self.config['ollama']['models']['embedding']
        )
        await self.medical_knowledge_rag.initialize_rag()
        
        # Check if prepopulated data exists
        if not self._is_medical_knowledge_populated():
            logger.info("📚 Populating medical knowledge with PubMed data...")
            await self.medical_knowledge_rag.populate_with_pubmed_data(
                articles_per_topic=10
            )
        
        # Initialize audio processing
        await self.audio_manager.initialize_audio_processing()
        
        logger.info("✅ Integrated Forensic System initialized successfully")
    
    def _is_medical_knowledge_populated(self) -> bool:
        """Check if medical knowledge RAG has been populated"""
        medical_dir = Path("./data/lightrag/medical_knowledge")
        return medical_dir.exists() and any(medical_dir.iterdir())
    
    async def create_patient_session(self, patient_data: Dict[str, Any]) -> str:
        """Create a new patient session with LGPD compliance"""
        session_id = str(uuid.uuid4())
        
        # Create patient session
        session = PatientSession(
            session_id=session_id,
            created_at=datetime.now(),
            patient_data=patient_data,
            retention_expiry=self.lgpd_manager.calculate_retention_expiry(datetime.now())
        )
        
        # Create patient-specific RAG instance
        patient_working_dir = f"./data/lightrag/patients/{session_id}"
        patient_rag = ForensicRAGPipeline(
            working_dir=patient_working_dir,
            llm_model=self.config['ollama']['models']['llm'],
            embedding_model=self.config['ollama']['models']['embedding'],
            enable_patient_instances=True
        )
        await patient_rag.initialize_async()
        
        # Add initial patient data to personal RAG
        patient_context = self._format_patient_data_for_rag(patient_data)
        await patient_rag.insert_content(patient_context)
        
        # Store session
        self.active_sessions[session_id] = session
        self.patient_rag_instances[session_id] = patient_rag
        
        # Save session to disk
        await self._save_session(session)
        
        logger.info(f"Created patient session: {session_id}")
        return session_id
    
    def _format_patient_data_for_rag(self, patient_data: Dict) -> str:
        """Format patient data for RAG insertion"""
        formatted_data = f"""
        DADOS DO PACIENTE - SESSÃO CONFIDENCIAL
        
        Informações Básicas:
        - Nome: {patient_data.get('nome', 'Não informado')}
        - Idade: {patient_data.get('idade', 'Não informada')}
        - Gênero: {patient_data.get('genero', 'Não informado')}
        
        Histórico Médico:
        {patient_data.get('historico_medico', 'Não informado')}
        
        Histórico Legal:
        {patient_data.get('historico_legal', 'Não informado')}
        
        Motivo da Avaliação:
        {patient_data.get('motivo_avaliacao', 'Não informado')}
        
        Observações Iniciais:
        {patient_data.get('observacoes', 'Nenhuma observação inicial')}
        
        Data de Cadastro: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        Tipo de Documento: Dados Iniciais do Paciente
        Categoria: Informações Confidenciais
        """
        return formatted_data
    
    async def generate_pre_consultation_report(self, session_id: str) -> str:
        """Generate preliminary pre-consultation report"""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        patient_rag = self.patient_rag_instances[session_id]
        
        # Query for pre-consultation analysis
        pre_consultation_prompt = f"""
        Com base nos dados iniciais do paciente, gere um relatório pré-consulta estruturado que inclua:
        
        1. RESUMO DOS DADOS INICIAIS
        2. PONTOS DE ATENÇÃO PARA A CONSULTA
        3. ÁREAS DE INVESTIGAÇÃO PRIORITÁRIAS
        4. INSTRUMENTOS DE AVALIAÇÃO RECOMENDADOS
        5. CONSIDERAÇÕES DE SEGURANÇA
        6. QUESTÕES ESPECÍFICAS PARA O HCR-20
        
        Utilize tanto o conhecimento médico geral quanto os dados específicos do paciente.
        Mantenha o foco em psiquiatria forense e avaliação de risco.
        """
        
        # Combine both RAG systems for comprehensive analysis
        medical_context = await self.medical_knowledge_rag.query_medical_knowledge(
            pre_consultation_prompt, mode="hybrid"
        )
        
        patient_context = await patient_rag.query_hybrid_retrieval(
            pre_consultation_prompt
        )
        
        # Generate comprehensive pre-consultation report
        final_prompt = f"""
        Gere um relatório pré-consulta estruturado combinando:
        
        CONTEXTO MÉDICO GERAL:
        {medical_context}
        
        CONTEXTO ESPECÍFICO DO PACIENTE:
        {patient_context}
        
        Formate como um relatório profissional em português brasileiro para uso do perito.
        """
        
        pre_consultation_report = await self.medical_knowledge_rag.query_medical_knowledge(
            final_prompt, mode="hybrid"
        )
        
        # Update session
        session.pre_consultation_report = pre_consultation_report
        await self._save_session(session)
        
        logger.info(f"Generated pre-consultation report for session {session_id}")
        return pre_consultation_report
    
    async def process_consultation_video(self, session_id: str, video_path: str) -> Dict[str, Any]:
        """Process consultation video and update patient RAG"""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        patient_rag = self.patient_rag_instances[session_id]
        
        # Process video for transcription and diarization
        logger.info(f"Processing consultation video for session {session_id}")
        video_results = await self.audio_manager.process_consultation_video(video_path)
        
        # Format transcript for RAG insertion
        transcript_content = self._format_transcript_for_rag(video_results)
        
        # Add transcript to patient RAG
        await patient_rag.insert_content(transcript_content)
        
        # Update session
        session.video_transcript = video_results['transcript']
        await self._save_session(session)
        
        logger.info(f"Processed consultation video for session {session_id}")
        return video_results
    
    def _format_transcript_for_rag(self, video_results: Dict) -> str:
        """Format video transcript for RAG insertion"""
        formatted_transcript = f"""
        TRANSCRIÇÃO DA CONSULTA PSIQUIÁTRICA
        
        Data da Consulta: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        Duração: {video_results.get('duration', 0):.2f} minutos
        Falantes Detectados: {video_results.get('speakers_detected', 0)}
        
        TRANSCRIÇÃO COMPLETA:
        {video_results['transcript']}
        
        SEGMENTOS POR FALANTE:
        """
        
        for segment in video_results.get('aligned_transcript', []):
            formatted_transcript += f"""
        [{segment['start']:.2f}s - {segment['end']:.2f}s] {segment['speaker']}: {segment['text']}
        """
        
        formatted_transcript += f"""
        
        Tipo de Documento: Transcrição de Consulta
        Categoria: Dados da Consulta Médica
        Confidencialidade: Alto
        """
        
        return formatted_transcript
    
    async def generate_final_report(self, session_id: str) -> str:
        """Generate final forensic psychiatry report with HCR-20 analysis"""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        patient_rag = self.patient_rag_instances[session_id]
        
        # Generate HCR-20 analysis
        logger.info(f"Generating HCR-20 analysis for session {session_id}")
        hcr20_analysis = await self.hcr20_manager.analyze_for_hcr20(
            session.patient_data,
            session.video_transcript or "",
            self.medical_knowledge_rag
        )
        
        # Generate comprehensive final report
        final_report_prompt = f"""
        Gere um relatório pericial psiquiátrico completo que inclua:
        
        1. IDENTIFICAÇÃO E DADOS BÁSICOS
        2. HISTÓRICO E ANTECEDENTES
        3. AVALIAÇÃO CLÍNICA ATUAL
        4. ANÁLISE DOS DADOS DA CONSULTA
        5. AVALIAÇÃO DE RISCO (HCR-20)
        6. CONCLUSÕES E RECOMENDAÇÕES
        7. RESPOSTAS AOS QUESITOS JUDICIAIS
        
        Utilize todos os dados disponíveis: dados iniciais, relatório pré-consulta, 
        transcrição da consulta e análise HCR-20.
        
        Mantenha rigor técnico conforme diretrizes do CFM e ABP.
        """
        
        # Combine all available data sources
        medical_guidance = await self.medical_knowledge_rag.query_medical_knowledge(
            final_report_prompt, mode="hybrid"
        )
        
        patient_summary = await patient_rag.query_hybrid_retrieval(
            final_report_prompt
        )
        
        # Generate final comprehensive report
        comprehensive_prompt = f"""
        Elabore um laudo pericial psiquiátrico completo em português brasileiro:
        
        ORIENTAÇÕES MÉDICAS GERAIS:
        {medical_guidance}
        
        DADOS ESPECÍFICOS DO PACIENTE:
        {patient_summary}
        
        ANÁLISE HCR-20:
        {json.dumps(hcr20_analysis, ensure_ascii=False, indent=2)}
        
        Formate como laudo pericial oficial seguindo padrões brasileiros.
        """
        
        final_report = await self.medical_knowledge_rag.query_medical_knowledge(
            comprehensive_prompt, mode="hybrid"
        )
        
        # Update session
        session.final_report = final_report
        session.hcr20_assessment = hcr20_analysis
        await self._save_session(session)
        
        logger.info(f"Generated final report for session {session_id}")
        return final_report
    
    async def chatbot_query(self, session_id: str, query: str) -> str:
        """Handle chatbot queries using both RAG systems"""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        patient_rag = self.patient_rag_instances[session_id]
        
        # Enhanced query with Portuguese context
        enhanced_query = f"""
        Responda à seguinte pergunta como um especialista em psiquiatria forense brasileira:
        
        {query}
        
        Utilize tanto conhecimento médico geral quanto dados específicos deste paciente.
        Mantenha foco na legislação brasileira e diretrizes do CFM/ABP quando relevante.
        """
        
        # Query both RAG systems
        medical_response = await self.medical_knowledge_rag.query_medical_knowledge(
            enhanced_query, mode="hybrid"
        )
        
        patient_response = await patient_rag.query_hybrid_retrieval(enhanced_query)
        
        # Combine responses
        combined_prompt = f"""
        Combine as seguintes informações para responder à pergunta do usuário:
        
        PERGUNTA: {query}
        
        CONHECIMENTO MÉDICO GERAL:
        {medical_response}
        
        DADOS ESPECÍFICOS DO PACIENTE:
        {patient_response}
        
        Forneça uma resposta integrada, precisa e profissional.
        """
        
        final_response = await self.medical_knowledge_rag.query_medical_knowledge(
            combined_prompt, mode="hybrid"
        )
        
        return final_response
    
    async def encrypt_and_archive_session(self, session_id: str) -> bool:
        """Encrypt and archive session data for LGPD compliance"""
        if session_id not in self.active_sessions:
            raise ValueError(f"Session {session_id} not found")
        
        session = self.active_sessions[session_id]
        
        # Encrypt patient data
        encrypted_data = self.lgpd_manager.encrypt_patient_data(session.to_dict())
        
        # Save encrypted session
        encrypted_file = self.session_storage_dir / f"{session_id}_encrypted.json"
        with open(encrypted_file, 'w', encoding='utf-8') as f:
            json.dump({"encrypted_data": encrypted_data}, f)
        
        # Archive patient RAG data
        patient_rag_dir = Path(f"./data/lightrag/patients/{session_id}")
        archived_dir = Path(f"./data/archived_patients/{session_id}")
        
        if patient_rag_dir.exists():
            archived_dir.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.move(str(patient_rag_dir), str(archived_dir))
        
        # Remove from active sessions
        del self.active_sessions[session_id]
        del self.patient_rag_instances[session_id]
        
        # Update session status
        session.encrypted = True
        
        logger.info(f"Encrypted and archived session {session_id}")
        return True
    
    async def _save_session(self, session: PatientSession):
        """Save session to disk"""
        session_file = self.session_storage_dir / f"{session.session_id}.json"
        with open(session_file, 'w', encoding='utf-8') as f:
            json.dump(session.to_dict(), f, ensure_ascii=False, indent=2)
    
    def get_session_statistics(self) -> Dict[str, Any]:
        """Get system statistics"""
        return {
            "active_sessions": len(self.active_sessions),
            "total_patient_rags": len(self.patient_rag_instances),
            "medical_knowledge_status": "initialized" if self.medical_knowledge_rag else "not_initialized",
            "audio_processing_status": "ready" if self.audio_manager.whisper_model else "not_ready",
            "gpu_memory_usage": self.gpu_manager.get_gpu_memory_info()
        }


# Main workflow functions
async def create_forensic_system() -> IntegratedForensicSystem:
    """Create and initialize the integrated forensic system"""
    system = IntegratedForensicSystem()
    await system.initialize_system()
    return system


async def run_complete_workflow_example():
    """Example of complete workflow from patient intake to final report"""
    # Initialize system
    system = await create_forensic_system()
    
    # Example patient data
    example_patient_data = {
        "nome": "Paciente Exemplo",
        "idade": 35,
        "genero": "Masculino",
        "historico_medico": "Histórico de transtorno bipolar, com episódios de mania",
        "historico_legal": "Processo por agressão em contexto de surto psicótico",
        "motivo_avaliacao": "Avaliação de imputabilidade penal",
        "observacoes": "Paciente colaborativo, mas com insight limitado"
    }
    
    # 1. Create patient session
    session_id = await system.create_patient_session(example_patient_data)
    print(f"✅ Sessão criada: {session_id}")
    
    # 2. Generate pre-consultation report
    pre_report = await system.generate_pre_consultation_report(session_id)
    print(f"✅ Relatório pré-consulta gerado ({len(pre_report)} caracteres)")
    
    # 3. Process consultation video (simulated)
    # video_results = await system.process_consultation_video(session_id, "path/to/video.mp4")
    
    # 4. Generate final report with HCR-20 analysis
    final_report = await system.generate_final_report(session_id)
    print(f"✅ Relatório final gerado ({len(final_report)} caracteres)")
    
    # 5. Chatbot interaction example
    chatbot_response = await system.chatbot_query(
        session_id, 
        "Quais são os principais fatores de risco identificados para este paciente?"
    )
    print(f"✅ Resposta do chatbot gerada ({len(chatbot_response)} caracteres)")
    
    # 6. Encrypt and archive session
    await system.encrypt_and_archive_session(session_id)
    print(f"✅ Sessão {session_id} criptografada e arquivada")
    
    # Print statistics
    stats = system.get_session_statistics()
    print(f"📊 Estatísticas do sistema: {stats}")


if __name__ == "__main__":
    asyncio.run(run_complete_workflow_example())
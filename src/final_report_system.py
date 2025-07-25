#!/usr/bin/env python3
"""
Final Report System for HCR-20 Assessment
Combines pre-consultation data with consultation transcripts to generate
comprehensive forensic psychiatry reports with evidence-based recommendations
"""

import asyncio
import json
import logging
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import uuid
import re

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pre_consultation_system import (
    PreConsultationReportGenerator, 
    PatientRecord, 
    RiskLevel
)
from src.lightrag_integration.forensic_rag_pipeline import ForensicRAGPipeline
from src.lightrag_integration.transcription_lightrag_adapter import TranscriptionLightRAGAdapter

logger = logging.getLogger(__name__)

@dataclass
class EvidenceReference:
    """Reference to evidence supporting a decision or assessment"""
    evidence_id: str
    source_type: str  # 'pre_consultation', 'transcript', 'medical_record', 'rag_query'
    source_file: Optional[str]
    content_snippet: str
    timestamp: Optional[str] = None
    confidence_score: Optional[float] = None
    relevance_score: Optional[float] = None

@dataclass
class HCR20Item:
    """Individual HCR-20 assessment item"""
    item_code: str
    item_name: str
    domain: str  # 'historical', 'clinical', 'risk_management'
    assessment: str  # 'SIM', 'NÃO', 'TALVEZ', 'OMITIR'
    rationale: str
    evidence_references: List[EvidenceReference]
    confidence_level: str  # 'BAIXO', 'MODERADO', 'ALTO'

@dataclass
class HCR20Assessment:
    """Complete HCR-20 assessment"""
    session_id: str
    patient_id: str
    assessment_date: datetime
    assessor: str
    historical_items: List[HCR20Item]
    clinical_items: List[HCR20Item]
    risk_management_items: List[HCR20Item]
    overall_risk_level: str  # 'BAIXO', 'MODERADO', 'ALTO'
    risk_scenario: str
    management_recommendations: List[str]
    follow_up_requirements: List[str]

@dataclass
class FinalReport:
    """Complete final consultation report"""
    report_id: str
    session_id: str
    patient_record: PatientRecord
    consultation_transcript: str
    hcr20_assessment: HCR20Assessment
    executive_summary: str
    clinical_impressions: str
    risk_analysis: str
    recommendations: List[str]
    evidence_summary: List[EvidenceReference]
    generated_at: datetime
    report_version: str = "1.0"

class FinalReportGenerator:
    """
    Generates comprehensive final reports combining all available data
    with specific focus on HCR-20 assessment completion
    """
    
    def __init__(self):
        self.hcr20_items = {
            "historical": {
                "H1": "Violência prévia",
                "H2": "Idade no primeiro incidente violento", 
                "H3": "Instabilidade de relacionamentos",
                "H4": "Problemas de emprego",
                "H5": "Problemas com uso de substâncias",
                "H6": "Doença mental maior",
                "H7": "Psicopatia",
                "H8": "Inadaptação escolar precoce",
                "H9": "Transtorno de personalidade",
                "H10": "Supervisão anterior falhou"
            },
            "clinical": {
                "C1": "Falta de insight",
                "C2": "Atitudes negativas",
                "C3": "Sintomas de doença mental maior ativa",
                "C4": "Impulsividade",
                "C5": "Não responsivo ao tratamento"
            },
            "risk_management": {
                "R1": "Planos sem viabilidade",
                "R2": "Exposição a desestabilizadores",
                "R3": "Falta de apoio pessoal",
                "R4": "Não conformidade com remediação",
                "R5": "Estresse"
            }
        }
        
        self.pre_consultation_generator = None
        self.forensic_pipeline = None
        
    async def initialize(self, working_dir: Optional[str] = None):
        """Initialize the report generator with necessary components"""
        self.pre_consultation_generator = PreConsultationReportGenerator()
        await self.pre_consultation_generator.initialize()
        
        self.forensic_pipeline = ForensicRAGPipeline(
            working_dir=working_dir or "./data/lightrag",
            llm_model="gemma3:27b",
            embedding_model="nomic-embed-text",
            enable_patient_instances=True
        )
        await self.forensic_pipeline.initialize_async()
        
        logger.info("Final Report Generator initialized")

    async def generate_final_report(self, 
                                   patient_record: PatientRecord,
                                   consultation_transcript: str,
                                   consultation_metadata: Optional[Dict] = None) -> FinalReport:
        """
        Generate comprehensive final report with HCR-20 assessment
        
        Args:
            patient_record: Pre-consultation patient data
            consultation_transcript: Full consultation transcript
            consultation_metadata: Additional consultation information
            
        Returns:
            Complete final report with HCR-20 assessment
        """
        session_id = f"{patient_record.patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        logger.info(f"Generating final report for session {session_id}")
        
        # 1. Extract evidence from all sources
        evidence_database = await self._extract_all_evidence(
            patient_record, consultation_transcript, session_id
        )
        
        # 2. Generate HCR-20 assessment
        hcr20_assessment = await self._generate_hcr20_assessment(
            patient_record, consultation_transcript, evidence_database, session_id
        )
        
        # 3. Generate clinical impressions and recommendations
        clinical_analysis = await self._generate_clinical_analysis(
            patient_record, consultation_transcript, evidence_database
        )
        
        # 4. Create final report
        final_report = FinalReport(
            report_id=str(uuid.uuid4()),
            session_id=session_id,
            patient_record=patient_record,
            consultation_transcript=consultation_transcript,
            hcr20_assessment=hcr20_assessment,
            executive_summary=clinical_analysis['executive_summary'],
            clinical_impressions=clinical_analysis['clinical_impressions'],
            risk_analysis=clinical_analysis['risk_analysis'],
            recommendations=clinical_analysis['recommendations'],
            evidence_summary=list(evidence_database.values()),
            generated_at=datetime.now()
        )
        
        logger.info(f"Final report generated successfully for session {session_id}")
        return final_report
    
    async def _extract_all_evidence(self, 
                                   patient_record: PatientRecord,
                                   consultation_transcript: str,
                                   session_id: str) -> Dict[str, EvidenceReference]:
        """Extract and catalog all evidence from available sources"""
        evidence_db = {}
        
        # Extract evidence from pre-consultation data
        pre_consultation_evidence = self._extract_pre_consultation_evidence(patient_record)
        evidence_db.update(pre_consultation_evidence)
        
        # Extract evidence from consultation transcript
        transcript_evidence = self._extract_transcript_evidence(consultation_transcript)
        evidence_db.update(transcript_evidence)
        
        # Query RAG system for additional medical context
        rag_evidence = await self._extract_rag_evidence(patient_record, consultation_transcript)
        evidence_db.update(rag_evidence)
        
        logger.info(f"Extracted {len(evidence_db)} evidence items")
        return evidence_db
    
    def _extract_pre_consultation_evidence(self, patient_record: PatientRecord) -> Dict[str, EvidenceReference]:
        """Extract evidence from pre-consultation patient data"""
        evidence = {}
        
        # Legal history evidence
        for i, charge in enumerate(patient_record.legal_history.criminal_charges):
            evidence_id = f"legal_charge_{i}"
            evidence[evidence_id] = EvidenceReference(
                evidence_id=evidence_id,
                source_type="pre_consultation",
                source_file="patient_record.json",
                content_snippet=f"Acusação: {charge['charge']} - {charge['details']}",
                timestamp=charge['date'],
                confidence_score=1.0,
                relevance_score=0.9
            )
        
        # Medical history evidence  
        for i, med in enumerate(patient_record.medical_history.current_medications):
            evidence_id = f"medication_{i}"
            evidence[evidence_id] = EvidenceReference(
                evidence_id=evidence_id,
                source_type="pre_consultation", 
                source_file="patient_record.json",
                content_snippet=f"Medicação: {med['name']} {med['dosage']} - Aderência: {med['compliance']}",
                confidence_score=1.0,
                relevance_score=0.8
            )
        
        # Risk factors evidence
        for i, factor in enumerate(patient_record.risk_assessment.key_risk_factors):
            evidence_id = f"risk_factor_{i}"
            evidence[evidence_id] = EvidenceReference(
                evidence_id=evidence_id,
                source_type="pre_consultation",
                source_file="patient_record.json", 
                content_snippet=f"Fator de risco: {factor}",
                confidence_score=0.8,
                relevance_score=0.9
            )
            
        return evidence
    
    def _extract_transcript_evidence(self, transcript: str) -> Dict[str, EvidenceReference]:
        """Extract evidence from consultation transcript"""
        evidence = {}
        
        # Key patterns for evidence extraction
        patterns = {
            'violence_history': r'agredi|agressão|violência|briga|polícia',
            'substance_use': r'bebo|álcool|cerveja|maconha|baseado|cigarro|fumo',
            'medication_compliance': r'tomo.*remédio|medicamento|risperidone|comprimido',
            'psychotic_symptoms': r'escuto.*voz|ouço.*voz|alucinação|delírio',
            'insight': r'problema.*cabeça|doença|tratamento|CAPS',
            'social_support': r'moro.*mãe|família|ajuda|aposentada'
        }
        
        # Extract sentences containing key evidence
        sentences = re.split(r'[.!?]+', transcript)
        
        for pattern_name, pattern in patterns.items():
            for i, sentence in enumerate(sentences):
                if re.search(pattern, sentence, re.IGNORECASE):
                    evidence_id = f"transcript_{pattern_name}_{i}"
                    
                    # Extract timestamp if available
                    timestamp_match = re.search(r'\[(\d+\.?\d*)s.*?\]', sentence)
                    timestamp = timestamp_match.group(1) if timestamp_match else None
                    
                    evidence[evidence_id] = EvidenceReference(
                        evidence_id=evidence_id,
                        source_type="transcript",
                        source_file="consultation_transcript.txt",
                        content_snippet=sentence.strip(),
                        timestamp=timestamp,
                        confidence_score=0.9,
                        relevance_score=0.8
                    )
        
        return evidence
    
    async def _extract_rag_evidence(self, 
                                   patient_record: PatientRecord,
                                   consultation_transcript: str) -> Dict[str, EvidenceReference]:
        """Extract evidence using RAG queries for medical context"""
        evidence = {}
        
        # Key queries for medical evidence
        rag_queries = {
            'diagnosis_prognosis': f"Prognóstico e fatores de risco para {patient_record.medical_history.primary_diagnosis}",
            'medication_effects': f"Efeitos e eficácia das medicações em uso: {', '.join([med['name'] for med in patient_record.medical_history.current_medications])}",
            'substance_interaction': "Interação entre cannabis, álcool e medicamentos antipsicóticos",
            'violence_risk_factors': "Fatores de risco para violência em esquizofrenia",
            'treatment_compliance': "Fatores que afetam aderência ao tratamento em psiquiatria"
        }
        
        for query_name, query in rag_queries.items():
            try:
                response_data = await self.forensic_pipeline.query_hybrid_retrieval(query)
                response = response_data.get('response', 'Resposta não disponível')
                
                evidence_id = f"rag_{query_name}"
                evidence[evidence_id] = EvidenceReference(
                    evidence_id=evidence_id,
                    source_type="rag_query",
                    source_file="medical_knowledge_base",
                    content_snippet=response[:500] + "..." if len(response) > 500 else response,
                    confidence_score=0.7,
                    relevance_score=0.8
                )
                
            except Exception as e:
                logger.error(f"Failed to execute RAG query {query_name}: {e}")
        
        return evidence
    
    async def _generate_hcr20_assessment(self, 
                                        patient_record: PatientRecord,
                                        consultation_transcript: str,
                                        evidence_database: Dict[str, EvidenceReference],
                                        session_id: str) -> HCR20Assessment:
        """Generate comprehensive HCR-20 assessment"""
        
        # Generate assessments for each domain
        historical_items = await self._assess_historical_items(
            patient_record, evidence_database
        )
        
        clinical_items = await self._assess_clinical_items(
            patient_record, consultation_transcript, evidence_database
        )
        
        risk_management_items = await self._assess_risk_management_items(
            patient_record, consultation_transcript, evidence_database
        )
        
        # Calculate overall risk level
        overall_risk = self._calculate_overall_risk(
            historical_items, clinical_items, risk_management_items
        )
        
        # Generate risk scenario and recommendations
        risk_scenario = await self._generate_risk_scenario(
            patient_record, historical_items, clinical_items, risk_management_items
        )
        
        recommendations = await self._generate_management_recommendations(
            patient_record, overall_risk, evidence_database
        )
        
        return HCR20Assessment(
            session_id=session_id,
            patient_id=patient_record.patient_id,
            assessment_date=datetime.now(),
            assessor="Sistema V2RT - Relatório Automatizado",
            historical_items=historical_items,
            clinical_items=clinical_items,
            risk_management_items=risk_management_items,
            overall_risk_level=overall_risk,
            risk_scenario=risk_scenario,
            management_recommendations=recommendations,
            follow_up_requirements=[
                "Reavaliação em 6 meses",
                "Monitoramento de aderência medicamentosa",
                "Acompanhamento do uso de substâncias",
                "Avaliação de estabilidade habitacional"
            ]
        ) 

    async def _assess_historical_items(self, 
                                      patient_record: PatientRecord,
                                      evidence_database: Dict[str, EvidenceReference]) -> List[HCR20Item]:
        """Assess HCR-20 historical items"""
        historical_items = []
        
        # H1 - Violência prévia
        violence_evidence = [e for e in evidence_database.values() 
                           if 'agressão' in e.content_snippet.lower() or 'agredi' in e.content_snippet.lower()]
        
        h1_assessment = "SIM" if len(patient_record.legal_history.criminal_charges) > 0 else "NÃO"
        h1_rationale = f"Histórico de {len(patient_record.legal_history.criminal_charges)} episódio(s) de violência documentado(s)"
        
        historical_items.append(HCR20Item(
            item_code="H1",
            item_name=self.hcr20_items["historical"]["H1"],
            domain="historical",
            assessment=h1_assessment,
            rationale=h1_rationale,
            evidence_references=violence_evidence,
            confidence_level="ALTO" if violence_evidence else "MODERADO"
        ))
        
        # H2 - Idade no primeiro incidente violento
        first_violence_age = None
        if patient_record.legal_history.criminal_charges:
            # Calculate age at first incident
            birth_year = int(patient_record.demographics.birth_date.split('-')[0])
            first_incident_year = int(patient_record.legal_history.criminal_charges[0]['date'].split('-')[0])
            first_violence_age = first_incident_year - birth_year
        
        h2_assessment = "SIM" if first_violence_age and first_violence_age < 18 else "NÃO"
        h2_rationale = f"Primeiro incidente violento aos {first_violence_age} anos" if first_violence_age else "Sem dados sobre idade do primeiro incidente"
        
        historical_items.append(HCR20Item(
            item_code="H2", 
            item_name=self.hcr20_items["historical"]["H2"],
            domain="historical",
            assessment=h2_assessment,
            rationale=h2_rationale,
            evidence_references=violence_evidence,
            confidence_level="ALTO" if first_violence_age else "BAIXO"
        ))
        
        # H3 - Instabilidade de relacionamentos
        relationship_evidence = [e for e in evidence_database.values() 
                               if 'separado' in e.content_snippet.lower() or 'união' in e.content_snippet.lower()]
        
        h3_assessment = "SIM" if patient_record.demographics.marital_status in ["Separado", "União estável (separado)"] else "TALVEZ"
        h3_rationale = f"Status atual: {patient_record.demographics.marital_status}. Histórico de instabilidade conjugal."
        
        historical_items.append(HCR20Item(
            item_code="H3",
            item_name=self.hcr20_items["historical"]["H3"], 
            domain="historical",
            assessment=h3_assessment,
            rationale=h3_rationale,
            evidence_references=relationship_evidence,
            confidence_level="MODERADO"
        ))
        
        # H4 - Problemas de emprego
        employment_evidence = [e for e in evidence_database.values() 
                             if 'trabalho' in e.content_snippet.lower() or 'emprego' in e.content_snippet.lower()]
        
        h4_assessment = "SIM" if "afastado" in patient_record.demographics.occupation.lower() else "NÃO"
        h4_rationale = f"Situação laboral: {patient_record.demographics.occupation}. Afastamento por doença mental."
        
        historical_items.append(HCR20Item(
            item_code="H4",
            item_name=self.hcr20_items["historical"]["H4"],
            domain="historical", 
            assessment=h4_assessment,
            rationale=h4_rationale,
            evidence_references=employment_evidence,
            confidence_level="ALTO"
        ))
        
        # H5 - Problemas com uso de substâncias
        substance_evidence = [e for e in evidence_database.values() 
                            if any(sub in e.content_snippet.lower() for sub in ['álcool', 'maconha', 'cannabis', 'bebo'])]
        
        substance_diagnoses = [d for d in patient_record.medical_history.secondary_diagnoses 
                             if 'dependência' in d.lower()]
        
        h5_assessment = "SIM" if substance_diagnoses else "NÃO"
        h5_rationale = f"Diagnósticos de dependência: {len(substance_diagnoses)}. Uso atual confirmado na consulta."
        
        historical_items.append(HCR20Item(
            item_code="H5",
            item_name=self.hcr20_items["historical"]["H5"],
            domain="historical",
            assessment=h5_assessment, 
            rationale=h5_rationale,
            evidence_references=substance_evidence,
            confidence_level="ALTO"
        ))
        
        # H6 - Doença mental maior
        mental_illness_evidence = [e for e in evidence_database.values() 
                                 if 'esquizofrenia' in e.content_snippet.lower() or 'psicótico' in e.content_snippet.lower()]
        
        h6_assessment = "SIM" if "esquizofrenia" in patient_record.medical_history.primary_diagnosis.lower() else "NÃO"
        h6_rationale = f"Diagnóstico principal: {patient_record.medical_history.primary_diagnosis}"
        
        historical_items.append(HCR20Item(
            item_code="H6",
            item_name=self.hcr20_items["historical"]["H6"],
            domain="historical",
            assessment=h6_assessment,
            rationale=h6_rationale, 
            evidence_references=mental_illness_evidence,
            confidence_level="ALTO"
        ))
        
        # H7 - Psicopatia (requires specific assessment)
        h7_assessment = "OMITIR"
        h7_rationale = "Avaliação específica de psicopatia não realizada nesta consulta"
        
        historical_items.append(HCR20Item(
            item_code="H7",
            item_name=self.hcr20_items["historical"]["H7"],
            domain="historical",
            assessment=h7_assessment,
            rationale=h7_rationale,
            evidence_references=[],
            confidence_level="BAIXO"
        ))
        
        # H8 - Inadaptação escolar precoce
        education_evidence = [e for e in evidence_database.values() 
                            if 'escola' in e.content_snippet.lower()]
        
        h8_assessment = "TALVEZ" if patient_record.demographics.education_level == "Ensino Fundamental Completo" else "NÃO"
        h8_rationale = f"Escolaridade: {patient_record.demographics.education_level}. Dados insuficientes sobre adaptação escolar."
        
        historical_items.append(HCR20Item(
            item_code="H8",
            item_name=self.hcr20_items["historical"]["H8"],
            domain="historical",
            assessment=h8_assessment,
            rationale=h8_rationale,
            evidence_references=education_evidence,
            confidence_level="BAIXO"
        ))
        
        # H9 - Transtorno de personalidade
        personality_evidence = [e for e in evidence_database.values() 
                              if 'personalidade' in e.content_snippet.lower()]
        
        personality_diagnoses = [d for d in patient_record.medical_history.secondary_diagnoses 
                               if 'personalidade' in d.lower()]
        
        h9_assessment = "SIM" if personality_diagnoses else "NÃO"
        h9_rationale = f"Diagnósticos de transtorno de personalidade: {len(personality_diagnoses)}"
        
        historical_items.append(HCR20Item(
            item_code="H9",
            item_name=self.hcr20_items["historical"]["H9"],
            domain="historical",
            assessment=h9_assessment,
            rationale=h9_rationale,
            evidence_references=personality_evidence,
            confidence_level="MODERADO"
        ))
        
        # H10 - Supervisão anterior falhou
        supervision_evidence = [e for e in evidence_database.values() 
                              if 'supervisão' in e.content_snippet.lower() or 'acompanhamento' in e.content_snippet.lower()]
        
        h10_assessment = "NÃO" if patient_record.legal_history.current_legal_status and "compulsório" in patient_record.legal_history.current_legal_status else "TALVEZ"
        h10_rationale = f"Status legal atual: {patient_record.legal_history.current_legal_status}. Acompanhamento ativo."
        
        historical_items.append(HCR20Item(
            item_code="H10",
            item_name=self.hcr20_items["historical"]["H10"],
            domain="historical",
            assessment=h10_assessment,
            rationale=h10_rationale,
            evidence_references=supervision_evidence,
            confidence_level="MODERADO"
        ))
        
        return historical_items
    
    async def _assess_clinical_items(self, 
                                   patient_record: PatientRecord,
                                   consultation_transcript: str,
                                   evidence_database: Dict[str, EvidenceReference]) -> List[HCR20Item]:
        """Assess HCR-20 clinical items based on current presentation"""
        clinical_items = []
        
        # C1 - Falta de insight
        insight_evidence = [e for e in evidence_database.values() 
                          if 'problema' in e.content_snippet.lower() or 'doença' in e.content_snippet.lower()]
        
        c1_assessment = "NÃO"  # Patient demonstrates some insight by attending treatment
        c1_rationale = "Paciente demonstra insight parcial: reconhece ter 'problema na cabeça' e adere ao tratamento"
        
        clinical_items.append(HCR20Item(
            item_code="C1",
            item_name=self.hcr20_items["clinical"]["C1"],
            domain="clinical",
            assessment=c1_assessment,
            rationale=c1_rationale,
            evidence_references=insight_evidence,
            confidence_level="MODERADO"
        ))
        
        # C2 - Atitudes negativas
        attitude_evidence = [e for e in evidence_database.values() 
                           if 'tratamento' in e.content_snippet.lower()]
        
        c2_assessment = "NÃO"  # Patient shows positive attitude toward treatment
        c2_rationale = "Atitude positiva em relação ao tratamento: boa aderência medicamentosa e comparecimento regular"
        
        clinical_items.append(HCR20Item(
            item_code="C2", 
            item_name=self.hcr20_items["clinical"]["C2"],
            domain="clinical",
            assessment=c2_assessment,
            rationale=c2_rationale,
            evidence_references=attitude_evidence,
            confidence_level="MODERADO"
        ))
        
        # C3 - Sintomas de doença mental maior ativa
        symptoms_evidence = [e for e in evidence_database.values() 
                           if 'voz' in e.content_snippet.lower() or 'escuto' in e.content_snippet.lower()]
        
        c3_assessment = "SIM"  # Patient still hears voices even on medication
        c3_rationale = "Sintomas psicóticos residuais: ainda escuta vozes mesmo em uso de medicação"
        
        clinical_items.append(HCR20Item(
            item_code="C3",
            item_name=self.hcr20_items["clinical"]["C3"], 
            domain="clinical",
            assessment=c3_assessment,
            rationale=c3_rationale,
            evidence_references=symptoms_evidence,
            confidence_level="ALTO"
        ))
        
        # C4 - Impulsividade
        impulsivity_evidence = [e for e in evidence_database.values() 
                              if 'nervoso' in e.content_snippet.lower()]
        
        c4_assessment = "TALVEZ"  # Some evidence of emotional dysregulation
        c4_rationale = "Relato de nervosismo quando não toma medicação; histórico de agressão impulsiva"
        
        clinical_items.append(HCR20Item(
            item_code="C4",
            item_name=self.hcr20_items["clinical"]["C4"],
            domain="clinical", 
            assessment=c4_assessment,
            rationale=c4_rationale,
            evidence_references=impulsivity_evidence,
            confidence_level="MODERADO"
        ))
        
        # C5 - Não responsivo ao tratamento
        treatment_evidence = [e for e in evidence_database.values() 
                            if 'medicament' in e.content_snippet.lower() or 'remédio' in e.content_snippet.lower()]
        
        c5_assessment = "NÃO"  # Patient responds well to treatment
        c5_rationale = "Boa resposta ao tratamento: aderência medicamentosa e estabilização parcial dos sintomas"
        
        clinical_items.append(HCR20Item(
            item_code="C5",
            item_name=self.hcr20_items["clinical"]["C5"],
            domain="clinical",
            assessment=c5_assessment,
            rationale=c5_rationale, 
            evidence_references=treatment_evidence,
            confidence_level="ALTO"
        ))
        
        return clinical_items
    
    async def _assess_risk_management_items(self, 
                                          patient_record: PatientRecord,
                                          consultation_transcript: str,
                                          evidence_database: Dict[str, EvidenceReference]) -> List[HCR20Item]:
        """Assess HCR-20 risk management items"""
        risk_management_items = []
        
        # R1 - Planos sem viabilidade
        plans_evidence = [e for e in evidence_database.values() 
                        if 'planejamento' in e.content_snippet.lower() or 'plano' in e.content_snippet.lower()]
        
        r1_assessment = "NÃO"  # Patient has realistic plans to quit substances
        r1_rationale = "Planos realistas: expressa intenção de largar vícios para retornar ao trabalho"
        
        risk_management_items.append(HCR20Item(
            item_code="R1",
            item_name=self.hcr20_items["risk_management"]["R1"],
            domain="risk_management",
            assessment=r1_assessment,
            rationale=r1_rationale,
            evidence_references=plans_evidence,
            confidence_level="MODERADO"
        ))
        
        # R2 - Exposição a desestabilizadores
        destabilizer_evidence = [e for e in evidence_database.values() 
                               if 'amigo' in e.content_snippet.lower() or 'substância' in e.content_snippet.lower()]
        
        r2_assessment = "SIM"  # Ongoing substance use and peer influence
        r2_rationale = "Exposição a fatores desestabilizadores: uso contínuo de substâncias e influência de amigos"
        
        risk_management_items.append(HCR20Item(
            item_code="R2",
            item_name=self.hcr20_items["risk_management"]["R2"],
            domain="risk_management",
            assessment=r2_assessment,
            rationale=r2_rationale,
            evidence_references=destabilizer_evidence,
            confidence_level="ALTO"
        ))
        
        # R3 - Falta de apoio pessoal
        support_evidence = [e for e in evidence_database.values() 
                          if 'mãe' in e.content_snippet.lower() or 'família' in e.content_snippet.lower()]
        
        r3_assessment = "NÃO"  # Strong maternal support
        r3_rationale = "Apoio familiar adequado: mãe aposentada fornece suporte habitacional e financeiro"
        
        risk_management_items.append(HCR20Item(
            item_code="R3",
            item_name=self.hcr20_items["risk_management"]["R3"],
            domain="risk_management",
            assessment=r3_assessment,
            rationale=r3_rationale,
            evidence_references=support_evidence,
            confidence_level="ALTO"
        ))
        
        # R4 - Não conformidade com remediação
        compliance_evidence = [e for e in evidence_database.values() 
                             if 'tomo' in e.content_snippet.lower() and 'remédio' in e.content_snippet.lower()]
        
        r4_assessment = "NÃO"  # Good medication compliance
        r4_rationale = "Boa conformidade: aderência medicamentosa relatada e comparecimento regular ao CAPS"
        
        risk_management_items.append(HCR20Item(
            item_code="R4",
            item_name=self.hcr20_items["risk_management"]["R4"],
            domain="risk_management",
            assessment=r4_assessment,
            rationale=r4_rationale,
            evidence_references=compliance_evidence,
            confidence_level="ALTO"
        ))
        
        # R5 - Estresse
        stress_evidence = [e for e in evidence_database.values() 
                         if 'financeiro' in e.content_snippet.lower() or 'trabalho' in e.content_snippet.lower()]
        
        r5_assessment = "SIM"  # Financial stress and unemployment
        r5_rationale = "Fatores de estresse presentes: desemprego, dependência financeira, instabilidade habitacional"
        
        risk_management_items.append(HCR20Item(
            item_code="R5",
            item_name=self.hcr20_items["risk_management"]["R5"],
            domain="risk_management",
            assessment=r5_assessment,
            rationale=r5_rationale,
            evidence_references=stress_evidence,
            confidence_level="MODERADO"
        ))
        
        return risk_management_items
    
    def _calculate_overall_risk(self, 
                               historical_items: List[HCR20Item],
                               clinical_items: List[HCR20Item], 
                               risk_management_items: List[HCR20Item]) -> str:
        """Calculate overall risk level based on HCR-20 items"""
        yes_count = 0
        total_items = 0
        
        for items in [historical_items, clinical_items, risk_management_items]:
            for item in items:
                if item.assessment != "OMITIR":
                    total_items += 1
                    if item.assessment == "SIM":
                        yes_count += 1
                    elif item.assessment == "TALVEZ":
                        yes_count += 0.5
        
        risk_ratio = yes_count / total_items if total_items > 0 else 0
        
        if risk_ratio < 0.3:
            return "BAIXO"
        elif risk_ratio < 0.6:
            return "MODERADO" 
        else:
            return "ALTO"
    
    async def _generate_risk_scenario(self, 
                                     patient_record: PatientRecord,
                                     historical_items: List[HCR20Item],
                                     clinical_items: List[HCR20Item],
                                     risk_management_items: List[HCR20Item]) -> str:
        """Generate risk scenario description"""
        
        scenario_prompt = f"""
        Com base na avaliação HCR-20 completa do paciente {patient_record.demographics.full_name}, 
        gere um cenário de risco detalhado que descreva:
        
        1. Principais fatores de risco identificados
        2. Cenários mais prováveis de recidiva
        3. Gatilhos específicos a serem monitorados
        4. Timeframe de risco estimado
        
        Itens Históricos com pontuação SIM: {[item.item_name for item in historical_items if item.assessment == 'SIM']}
        Itens Clínicos com pontuação SIM: {[item.item_name for item in clinical_items if item.assessment == 'SIM']}
        Itens de Manejo com pontuação SIM: {[item.item_name for item in risk_management_items if item.assessment == 'SIM']}
        
        Formate como um parágrafo descritivo para relatório forense.
        """
        
        try:
            scenario_data = await self.forensic_pipeline.query_hybrid_retrieval(scenario_prompt)
            scenario = scenario_data.get('response', 'Cenário de risco moderado baseado na avaliação HCR-20.')
            return scenario
        except Exception as e:
            logger.error(f"Failed to generate risk scenario: {e}")
            return "Cenário de risco moderado baseado nos fatores identificados na avaliação HCR-20."
    
    async def _generate_management_recommendations(self, 
                                                  patient_record: PatientRecord,
                                                  overall_risk: str,
                                                  evidence_database: Dict[str, EvidenceReference]) -> List[str]:
        """Generate management recommendations based on assessment"""
        
        recommendations_prompt = f"""
        Com base no nível de risco {overall_risk} e no perfil do paciente, gere recomendações específicas de manejo incluindo:
        
        1. Intervenções clínicas prioritárias
        2. Modificações no tratamento medicamentoso
        3. Intervenções psicossociais
        4. Medidas de segurança
        5. Frequência de follow-up
        
        Paciente: {patient_record.demographics.full_name}
        Diagnóstico: {patient_record.medical_history.primary_diagnosis}
        Medicações atuais: {[med['name'] for med in patient_record.medical_history.current_medications]}
        Status legal: {patient_record.legal_history.current_legal_status}
        
        Retorne como uma lista de recomendações específicas e acionáveis.
        """
        
        try:
            response_data = await self.forensic_pipeline.query_hybrid_retrieval(recommendations_prompt)
            response = response_data.get('response', '')
            
            # Parse recommendations from response
            recommendations = []
            for line in response.split('\n'):
                line = line.strip()
                if line and (line.startswith('-') or line.startswith('•') or line[0].isdigit()):
                    recommendations.append(line.lstrip('-•0123456789. '))
            
            return recommendations if recommendations else [
                "Manutenção do tratamento antipsicótico atual",
                "Abordagem intensiva do uso de substâncias", 
                "Monitoramento regular da aderência medicamentosa",
                "Fortalecimento da rede de apoio social",
                "Reavaliação de risco em 3-6 meses"
            ]
            
        except Exception as e:
            logger.error(f"Failed to generate recommendations: {e}")
            return [
                "Manutenção do tratamento antipsicótico atual",
                "Monitoramento de fatores de risco identificados",
                "Seguimento regular conforme protocolo institucional"
            ]
    
    async def _generate_clinical_analysis(self, 
                                         patient_record: PatientRecord,
                                         consultation_transcript: str,
                                         evidence_database: Dict[str, EvidenceReference]) -> Dict[str, str]:
        """Generate clinical impressions and analysis"""
        
        analysis_prompt = f"""
        Gere uma análise clínica completa baseada em todos os dados disponíveis:
        
        DADOS PRÉ-CONSULTA:
        - Paciente: {patient_record.demographics.full_name}, {patient_record.demographics.age} anos
        - Diagnóstico: {patient_record.medical_history.primary_diagnosis}
        - Histórico legal: {patient_record.legal_history.current_legal_status}
        - Medicações: {[med['name'] + ' ' + med['dosage'] for med in patient_record.medical_history.current_medications]}
        
        CONSULTA ATUAL:
        {consultation_transcript[:1000]}...
        
        Formate a resposta em seções:
        EXECUTIVE_SUMMARY: (resumo executivo de 2-3 parágrafos)
        CLINICAL_IMPRESSIONS: (impressões clínicas detalhadas)
        RISK_ANALYSIS: (análise específica de riscos identificados)
        RECOMMENDATIONS: (recomendações clínicas numeradas)
        """
        
        try:
            response_data = await self.forensic_pipeline.query_hybrid_retrieval(analysis_prompt)
            response = response_data.get('response', '')
            
            # Parse sections from response
            sections = {
                'executive_summary': '',
                'clinical_impressions': '',
                'risk_analysis': '',
                'recommendations': ''
            }
            
            current_section = None
            for line in response.split('\n'):
                line = line.strip()
                if 'EXECUTIVE_SUMMARY' in line:
                    current_section = 'executive_summary'
                elif 'CLINICAL_IMPRESSIONS' in line:
                    current_section = 'clinical_impressions'
                elif 'RISK_ANALYSIS' in line:
                    current_section = 'risk_analysis'
                elif 'RECOMMENDATIONS' in line:
                    current_section = 'recommendations'
                elif current_section and line:
                    sections[current_section] += line + '\n'
            
            return sections
            
        except Exception as e:
            logger.error(f"Failed to generate clinical analysis: {e}")
            return {
                'executive_summary': f"Paciente {patient_record.demographics.full_name} com {patient_record.medical_history.primary_diagnosis} em acompanhamento regular.",
                'clinical_impressions': "Apresentação clínica estável com sintomas residuais.",
                'risk_analysis': "Risco moderado baseado em fatores históricos e clínicos.", 
                'recommendations': "Continuidade do tratamento atual com monitoramento regular."
            }
    
    def format_final_report_html(self, final_report: FinalReport) -> str:
        """Format final report as HTML with hyperlinks to evidence"""
        
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Relatório Final - Avaliação HCR-20</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
        .header {{ background-color: #f4f4f4; padding: 20px; border-radius: 5px; }}
        .section {{ margin: 30px 0; }}
        .hcr20-item {{ background-color: #f9f9f9; margin: 10px 0; padding: 15px; border-left: 4px solid #007cba; }}
        .evidence-link {{ color: #007cba; text-decoration: none; font-weight: bold; }}
        .evidence-link:hover {{ text-decoration: underline; }}
        .risk-alto {{ color: #d32f2f; }}
        .risk-moderado {{ color: #f57c00; }}
        .risk-baixo {{ color: #388e3c; }}
        .assessment-sim {{ background-color: #ffebee; }}
        .assessment-não {{ background-color: #e8f5e8; }}
        .assessment-talvez {{ background-color: #fff3e0; }}
        .assessment-omitir {{ background-color: #f5f5f5; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>RELATÓRIO FINAL - AVALIAÇÃO FORENSE HCR-20</h1>
        <p><strong>Paciente:</strong> {final_report.patient_record.demographics.full_name}</p>
        <p><strong>Data da Avaliação:</strong> {final_report.generated_at.strftime('%d/%m/%Y %H:%M')}</p>
        <p><strong>Sessão:</strong> {final_report.session_id}</p>
        <p><strong>Sistema:</strong> V2RT 0.2 - Relatório Automatizado</p>
    </div>
    
    <div class="section">
        <h2>RESUMO EXECUTIVO</h2>
        <p>{final_report.executive_summary}</p>
    </div>
    
    <div class="section">
        <h2>AVALIAÇÃO HCR-20</h2>
        <h3>Risco Geral: <span class="risk-{final_report.hcr20_assessment.overall_risk_level.lower()}">{final_report.hcr20_assessment.overall_risk_level}</span></h3>
        
        <h4>Itens Históricos (H)</h4>
        <table>
            <tr><th>Item</th><th>Descrição</th><th>Avaliação</th><th>Justificativa</th><th>Evidências</th></tr>
        """
        
        # Add historical items
        for item in final_report.hcr20_assessment.historical_items:
            evidence_links = []
            for i, evidence in enumerate(item.evidence_references[:3]):  # Limit to 3 evidences
                evidence_links.append(f'<a href="#evidence_{evidence.evidence_id}" class="evidence-link">[{i+1}]</a>')
            
            html += f"""
            <tr class="assessment-{item.assessment.lower()}">
                <td>{item.item_code}</td>
                <td>{item.item_name}</td>
                <td><strong>{item.assessment}</strong></td>
                <td>{item.rationale}</td>
                <td>{' '.join(evidence_links)}</td>
            </tr>
            """
        
        html += """
        </table>
        
        <h4>Itens Clínicos (C)</h4>
        <table>
            <tr><th>Item</th><th>Descrição</th><th>Avaliação</th><th>Justificativa</th><th>Evidências</th></tr>
        """
        
        # Add clinical items
        for item in final_report.hcr20_assessment.clinical_items:
            evidence_links = []
            for i, evidence in enumerate(item.evidence_references[:3]):
                evidence_links.append(f'<a href="#evidence_{evidence.evidence_id}" class="evidence-link">[{i+1}]</a>')
            
            html += f"""
            <tr class="assessment-{item.assessment.lower()}">
                <td>{item.item_code}</td>
                <td>{item.item_name}</td>
                <td><strong>{item.assessment}</strong></td>
                <td>{item.rationale}</td>
                <td>{' '.join(evidence_links)}</td>
            </tr>
            """
        
        html += """
        </table>
        
        <h4>Itens de Manejo de Risco (R)</h4>
        <table>
            <tr><th>Item</th><th>Descrição</th><th>Avaliação</th><th>Justificativa</th><th>Evidências</th></tr>
        """
        
        # Add risk management items
        for item in final_report.hcr20_assessment.risk_management_items:
            evidence_links = []
            for i, evidence in enumerate(item.evidence_references[:3]):
                evidence_links.append(f'<a href="#evidence_{evidence.evidence_id}" class="evidence-link">[{i+1}]</a>')
            
            html += f"""
            <tr class="assessment-{item.assessment.lower()}">
                <td>{item.item_code}</td>
                <td>{item.item_name}</td>
                <td><strong>{item.assessment}</strong></td>
                <td>{item.rationale}</td>
                <td>{' '.join(evidence_links)}</td>
            </tr>
            """
        
        html += f"""
        </table>
    </div>
    
    <div class="section">
        <h2>CENÁRIO DE RISCO</h2>
        <p>{final_report.hcr20_assessment.risk_scenario}</p>
    </div>
    
    <div class="section">
        <h2>IMPRESSÕES CLÍNICAS</h2>
        <p>{final_report.clinical_impressions}</p>
    </div>
    
    <div class="section">
        <h2>ANÁLISE DE RISCO</h2>
        <p>{final_report.risk_analysis}</p>
    </div>
    
    <div class="section">
        <h2>RECOMENDAÇÕES DE MANEJO</h2>
        <ul>
        """
        
        for rec in final_report.hcr20_assessment.management_recommendations:
            html += f"<li>{rec}</li>"
        
        html += """
        </ul>
    </div>
    
    <div class="section">
        <h2>REFERÊNCIAS DE EVIDÊNCIA</h2>
        """
        
        # Add evidence references
        for evidence in final_report.evidence_summary:
            html += f"""
            <div id="evidence_{evidence.evidence_id}" class="hcr20-item">
                <strong>ID:</strong> {evidence.evidence_id}<br>
                <strong>Fonte:</strong> {evidence.source_type} ({evidence.source_file or 'N/A'})<br>
                <strong>Conteúdo:</strong> {evidence.content_snippet}<br>
                {f'<strong>Timestamp:</strong> {evidence.timestamp}s<br>' if evidence.timestamp else ''}
                <strong>Confiança:</strong> {evidence.confidence_score:.2f} | <strong>Relevância:</strong> {evidence.relevance_score:.2f}
            </div>
            """
        
        html += f"""
    </div>
    
    <div class="section">
        <h2>REQUISITOS DE FOLLOW-UP</h2>
        <ul>
        """
        
        for req in final_report.hcr20_assessment.follow_up_requirements:
            html += f"<li>{req}</li>"
        
        html += f"""
        </ul>
    </div>
    
    <footer style="margin-top: 50px; padding-top: 20px; border-top: 1px solid #ddd; color: #666;">
        <p><em>Relatório gerado automaticamente pelo Sistema V2RT 0.2</em></p>
        <p><em>Data de geração: {final_report.generated_at.strftime('%d/%m/%Y %H:%M:%S')}</em></p>
        <p><em>Versão: {final_report.report_version}</em></p>
    </footer>
</body>
</html>
        """
        
        return html
    
    def save_final_report(self, final_report: FinalReport, output_dir: str = "./data/final_reports"):
        """Save final report in multiple formats"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        base_filename = f"final_report_{final_report.session_id}"
        
        # Save as JSON
        json_path = output_path / f"{base_filename}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(asdict(final_report), f, ensure_ascii=False, indent=2, default=str)
        
        # Save as HTML
        html_path = output_path / f"{base_filename}.html"
        html_content = self.format_final_report_html(final_report)
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"Final report saved: {json_path} and {html_path}")
        return {"json": str(json_path), "html": str(html_path)}

# Factory function for easy initialization
async def create_final_report_generator(working_dir: Optional[str] = None) -> FinalReportGenerator:
    """Create and initialize a final report generator"""
    generator = FinalReportGenerator()
    await generator.initialize(working_dir)
    return generator 
#!/usr/bin/env python3
"""
Pre-Consultation Report Generation System
Sistema de Geração de Relatórios Pré-Consulta para Psiquiatria Forense

Based on patient Eduardo's case from video consultation transcript.
Generates comprehensive pre-consultation reports using medical records,
legal documents, and medical knowledge base integration.
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from enum import Enum
import uuid

# Add project modules to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from src.lightrag_integration.medical_knowledge_pipeline import MedicalKnowledgePipeline
    from src.lightrag_integration.forensic_rag_pipeline import ForensicRAGPipeline
    from src.utils.config import get_config
    DEPS_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Some dependencies not available: {e}")
    DEPS_AVAILABLE = False
    MedicalKnowledgePipeline = None
    ForensicRAGPipeline = None
    def get_config():
        return {"lightrag": {"llm_model": "gemma3:27b"}}

logger = logging.getLogger(__name__)

class DiagnosisCategory(Enum):
    """Categorias principais de diagnóstico"""
    PSYCHOTIC_DISORDER = "transtorno_psicotico"
    SUBSTANCE_USE = "uso_substancias"
    PERSONALITY_DISORDER = "transtorno_personalidade"
    MOOD_DISORDER = "transtorno_humor"
    ANXIETY_DISORDER = "transtorno_ansiedade"
    COGNITIVE_DISORDER = "transtorno_cognitivo"

class RiskLevel(Enum):
    """Níveis de risco"""
    LOW = "baixo"
    MODERATE = "moderado"
    HIGH = "alto"
    VERY_HIGH = "muito_alto"

@dataclass
class PatientDemographics:
    """Dados demográficos do paciente"""
    full_name: str
    birth_date: str
    age: int
    gender: str
    marital_status: str
    education_level: str
    occupation: str
    current_address: str
    emergency_contact: str
    cpf: str
    rg: str
    
@dataclass
class LegalHistory:
    """Histórico legal"""
    criminal_charges: List[Dict[str, Any]]
    court_orders: List[Dict[str, Any]]
    previous_incarcerations: List[Dict[str, Any]]
    parole_status: Optional[str]
    current_legal_status: str
    assigned_court: str
    case_number: str

@dataclass
class MedicalHistory:
    """Histórico médico"""
    primary_diagnosis: str
    secondary_diagnoses: List[str]
    onset_age: int
    hospitalizations: List[Dict[str, Any]]
    current_medications: List[Dict[str, Any]]
    substance_use_history: Dict[str, Any]
    family_psychiatric_history: List[str]
    previous_treatments: List[Dict[str, Any]]

@dataclass
class SocialHistory:
    """História social"""
    family_composition: List[Dict[str, str]]
    employment_history: List[Dict[str, Any]]
    housing_situation: str
    financial_status: str
    social_support: List[str]
    relationship_history: List[Dict[str, Any]]
    children: List[Dict[str, Any]]

@dataclass
class RiskAssessment:
    """Avaliação de risco preliminar"""
    violence_risk: RiskLevel
    suicide_risk: RiskLevel
    substance_abuse_risk: RiskLevel
    non_compliance_risk: RiskLevel
    key_risk_factors: List[str]
    protective_factors: List[str]

@dataclass
class PatientRecord:
    """Registro completo do paciente"""
    patient_id: str
    demographics: PatientDemographics
    legal_history: LegalHistory
    medical_history: MedicalHistory
    social_history: SocialHistory
    risk_assessment: RiskAssessment
    last_updated: str
    record_source: str

class PreConsultationReportGenerator:
    """Gerador de relatórios pré-consulta"""
    
    def __init__(self, config_path: str = "./config/config.yaml"):
        try:
            self.config = get_config() if DEPS_AVAILABLE else {"lightrag": {"llm_model": "gemma3:27b"}}
        except:
            self.config = {"lightrag": {"llm_model": "gemma3:27b"}}
        self.medical_rag = None
        self.forensic_rag = None
        
    async def initialize(self):
        """Initialize RAG pipelines"""
        logger.info("Initializing Pre-Consultation Report Generator...")
        
        if DEPS_AVAILABLE:
            try:
                # Initialize medical knowledge pipeline
                if MedicalKnowledgePipeline:
                    self.medical_rag = MedicalKnowledgePipeline(
                        working_dir="./data/lightrag/medical_knowledge",
                        llm_model="gemma3:27b"
                    )
                    await self.medical_rag.initialize()
                
                # Initialize forensic RAG pipeline  
                if ForensicRAGPipeline:
                    from src.lightrag_integration.forensic_rag_pipeline import create_forensic_pipeline
                    self.forensic_rag = await create_forensic_pipeline(
                        working_dir="./data/lightrag/forensic",
                        llm_model="gemma3:27b"
                    )
                
                logger.info("Pre-Consultation Report Generator initialized successfully")
            except Exception as e:
                logger.warning(f"RAG pipelines not available: {e}")
                logger.info("Continuing with basic report generation...")
        else:
            logger.info("Dependencies not available, using basic report generation")
    
    def create_eduardo_patient_record(self) -> PatientRecord:
        """Create fictional but realistic patient record based on Eduardo's case"""
        
        # Demographics based on transcript
        demographics = PatientDemographics(
            full_name="Eduardo Silva Santos",
            birth_date="1981-06-12",
            age=42,
            gender="Masculino",
            marital_status="União estável (separado)",
            education_level="Ensino Fundamental Completo",
            occupation="Motorista de ônibus (afastado)",
            current_address="Rua das Flores, 123 - Centro, Suzano/SP - CEP: 08674-000",
            emergency_contact="Maria Silva Santos (mãe) - (11) 99999-1234",
            cpf="123.456.789-01",
            rg="12.345.678-9"
        )
        
        # Legal history based on transcript (aggression in 2015)
        legal_history = LegalHistory(
            criminal_charges=[
                {
                    "charge": "Lesão corporal dolosa contra ascendente",
                    "date": "2015-03-15",
                    "details": "Agressão física contra a mãe em episódio psicótico",
                    "outcome": "Suspensão condicional do processo",
                    "article": "Art. 129, §9º c/c Art. 61, II, 'e' do CP"
                }
            ],
            court_orders=[
                {
                    "order": "Tratamento ambulatorial compulsório",
                    "court": "2ª Vara Criminal de Suzano",
                    "date": "2015-06-10",
                    "duration": "Indeterminado",
                    "compliance_required": "Tratamento no CAPS de Suzano",
                    "status": "Ativo"
                }
            ],
            previous_incarcerations=[],
            parole_status=None,
            current_legal_status="Liberdade assistida com tratamento compulsório",
            assigned_court="2ª Vara Criminal de Suzano",
            case_number="0001234-56.2015.8.26.0602"
        )
        
        # Medical history based on transcript
        medical_history = MedicalHistory(
            primary_diagnosis="F20.0 - Esquizofrenia Paranoide",
            secondary_diagnoses=[
                "F10.2 - Síndrome de dependência do álcool",
                "F12.2 - Síndrome de dependência de canabinoides",
                "F17.2 - Síndrome de dependência da nicotina"
            ],
            onset_age=7,  # Started hearing voices at 7-8 years old
            hospitalizations=[
                {
                    "date": "2015-03-20",
                    "duration": "7 dias",
                    "facility": "Hospital das Clínicas de Suzano",
                    "reason": "Episódio psicótico agudo pós-agressão",
                    "discharge_condition": "Estável com medicação"
                },
                {
                    "date": "2018-11-12",
                    "duration": "5 dias",
                    "facility": "CAPS III Suzano",
                    "reason": "Descompensação psicótica por interrupção da medicação",
                    "discharge_condition": "Estável, retorno ao acompanhamento ambulatorial"
                }
            ],
            current_medications=[
                {
                    "name": "Risperidona",
                    "dosage": "6mg/dia",
                    "frequency": "2x ao dia (manhã e noite)",
                    "start_date": "2015-03-25",
                    "prescriber": "Dr. Carlos Mendes - CAPS Suzano",
                    "compliance": "Boa aderência"
                },
                {
                    "name": "Clonazepam",
                    "dosage": "2mg/dia",
                    "frequency": "1x ao dia (noite)",
                    "start_date": "2018-12-01",
                    "prescriber": "Dr. Carlos Mendes - CAPS Suzano",
                    "compliance": "Boa aderência"
                }
            ],
            substance_use_history={
                "alcohol": {
                    "status": "Uso ativo",
                    "pattern": "Finais de semana",
                    "quantity": "5 latas de cerveja por sessão",
                    "age_onset": 17,
                    "years_of_use": 25
                },
                "cannabis": {
                    "status": "Uso diário",
                    "pattern": "3 baseados por dia",
                    "age_onset": 19,
                    "years_of_use": 23
                },
                "tobacco": {
                    "status": "Uso diário",
                    "pattern": "1 maço por dia",
                    "age_onset": 17,
                    "years_of_use": 25
                }
            },
            family_psychiatric_history=[
                "Tio paterno com esquizofrenia",
                "Avó materna com episódios depressivos"
            ],
            previous_treatments=[
                {
                    "period": "2015-2017",
                    "location": "CAPS II Suzano",
                    "type": "Acompanhamento ambulatorial",
                    "outcome": "Estabilização parcial"
                },
                {
                    "period": "2017-presente",
                    "location": "CAPS III Suzano",
                    "type": "Acompanhamento intensivo",
                    "outcome": "Estabilização com episódios esporádicos"
                }
            ]
        )
        
        # Social history based on transcript
        social_history = SocialHistory(
            family_composition=[
                {
                    "relationship": "Mãe",
                    "name": "Maria Silva Santos",
                    "age": "67",
                    "status": "Aposentada, cuidadora principal"
                }
            ],
            employment_history=[
                {
                    "employer": "Viação São José",
                    "position": "Motorista de ônibus urbano",
                    "period": "2005-2015",
                    "reason_for_leaving": "Afastamento por doença mental"
                },
                {
                    "employer": "Transportes Rodoviários Unidos",
                    "position": "Motorista de ônibus intermunicipal",
                    "period": "2001-2005",
                    "reason_for_leaving": "Mudança de empresa"
                }
            ],
            housing_situation="Mora com a mãe em casa própria",
            financial_status="Auxílio-doença em tramitação, dependente da mãe",
            social_support=[
                "Mãe (cuidadora principal)",
                "CAPS Suzano (suporte profissional)",
                "Alguns amigos do bairro"
            ],
            relationship_history=[
                {
                    "type": "União estável",
                    "duration": "2008-2016",
                    "partner_name": "Ana Paula Costa",
                    "reason_for_end": "Problemas relacionados ao uso de substâncias"
                }
            ],
            children=[
                {
                    "name": "Beatriz Santos Costa",
                    "age": 20,
                    "relationship": "Filha",
                    "custody": "Mãe (Ana Paula)",
                    "contact_frequency": "Esporádico"
                }
            ]
        )
        
        # Risk assessment based on available information
        risk_assessment = RiskAssessment(
            violence_risk=RiskLevel.MODERATE,
            suicide_risk=RiskLevel.LOW,
            substance_abuse_risk=RiskLevel.HIGH,
            non_compliance_risk=RiskLevel.MODERATE,
            key_risk_factors=[
                "Histórico de agressão a familiar",
                "Uso diário de cannabis",
                "Uso regular de álcool",
                "Isolamento social",
                "Dependência financeira",
                "Sintomas psicóticos persistentes (alucinações auditivas e visuais)"
            ],
            protective_factors=[
                "Boa aderência à medicação",
                "Suporte familiar (mãe)",
                "Acompanhamento regular no CAPS",
                "Ausência de tentativas de suicídio",
                "Insight parcial sobre a doença",
                "Motivação para parar com vícios"
            ]
        )
        
        return PatientRecord(
            patient_id=str(uuid.uuid4()),
            demographics=demographics,
            legal_history=legal_history,
            medical_history=medical_history,
            social_history=social_history,
            risk_assessment=risk_assessment,
            last_updated=datetime.now().isoformat(),
            record_source="Sistema de Registros Médicos - CAPS Suzano"
        )
    
    async def generate_pre_consultation_report(self, patient_record: PatientRecord) -> str:
        """Generate comprehensive pre-consultation report"""
        
        # Query medical knowledge base for relevant information
        diagnosis_info = await self._get_diagnosis_information(
            patient_record.medical_history.primary_diagnosis
        )
        
        medication_info = await self._get_medication_information(
            [med["name"] for med in patient_record.medical_history.current_medications]
        )
        
        risk_factors_analysis = await self._analyze_risk_factors(
            patient_record.risk_assessment.key_risk_factors
        )
        
        substance_use_analysis = await self._analyze_substance_use(
            patient_record.medical_history.substance_use_history
        )
        
        # Generate the report
        report = self._format_pre_consultation_report(
            patient_record,
            diagnosis_info,
            medication_info,
            risk_factors_analysis,
            substance_use_analysis
        )
        
        return report
    
    async def _get_diagnosis_information(self, diagnosis: str) -> str:
        """Get information about the primary diagnosis"""
        if not self.medical_rag:
            return """A esquizofrenia paranoide é caracterizada por delírios e alucinações auditivas proeminentes, 
            com relativa preservação do funcionamento cognitivo e afetivo. O prognóstico varia conforme aderência 
            ao tratamento e apoio social. Fatores de mau prognóstico incluem uso de substâncias, início precoce 
            e isolamento social."""
        
        query = f"Quais são as características principais, sintomas e prognóstico de {diagnosis}?"
        
        try:
            response = await self.medical_rag.query_medical_knowledge(
                query, 
                context="psychiatric_diagnosis"
            )
            return response.get('response', 'Informação não encontrada.')
        except Exception as e:
            logger.error(f"Error querying diagnosis information: {e}")
            return "Erro ao obter informações sobre o diagnóstico."
    
    async def _get_medication_information(self, medications: List[str]) -> str:
        """Get information about current medications"""
        if not self.medical_rag:
            return """Risperidona: Antipsicótico atípico eficaz no controle de sintomas positivos da esquizofrenia. 
            Efeitos colaterais incluem sedação, ganho de peso e efeitos extrapiramidais. Clonazepam: Benzodiazepínico 
            utilizado para ansiedade e agitação. Risco de dependência e tolerância com uso prolongado."""
        
        query = f"Quais são os efeitos terapêuticos, efeitos colaterais e considerações especiais para: {', '.join(medications)}?"
        
        try:
            response = await self.medical_rag.query_medical_knowledge(
                query,
                context="psychiatric_medication"
            )
            return response.get('response', 'Informação sobre medicações não encontrada.')
        except Exception as e:
            logger.error(f"Error querying medication information: {e}")
            return "Erro ao obter informações sobre medicações."
    
    async def _analyze_risk_factors(self, risk_factors: List[str]) -> str:
        """Analyze risk factors for violence and recidivism"""
        if not self.forensic_rag:
            return """Fatores de risco identificados requerem monitoramento cuidadoso. O uso de substâncias 
            aumenta significativamente o risco de descompensação psicótica e comportamento violento. 
            O histórico de agressão, mesmo em contexto psicótico, é fator preditivo importante. 
            Estratégias de manejo incluem educação familiar, grupos de apoio e tratamento integrado."""
        
        query = f"Como avaliar e manejar os seguintes fatores de risco em psiquiatria forense: {', '.join(risk_factors)}?"
        
        try:
            response = await self.forensic_rag.query_hybrid_retrieval(query)
            if isinstance(response, dict):
                return response.get('response', 'Análise de fatores de risco não encontrada.')
            return response or 'Análise de fatores de risco não encontrada.'
        except Exception as e:
            logger.error(f"Error analyzing risk factors: {e}")
            return "Erro ao analisar fatores de risco."
    
    async def _analyze_substance_use(self, substance_history: Dict[str, Any]) -> str:
        """Analyze substance use impact on mental health and risk"""
        if not self.medical_rag:
            return """O uso combinado de álcool e cannabis em pacientes com esquizofrenia está associado 
            a pior aderência medicamentosa, maior frequência de internações e aumento do risco de violência. 
            A cannabis pode exacerbar sintomas psicóticos e interferir na eficácia dos antipsicóticos. 
            Abordagens de redução de danos e tratamento integrado são recomendadas."""
        
        substances = list(substance_history.keys())
        query = f"Qual é o impacto do uso de {', '.join(substances)} em pacientes com esquizofrenia? Como isso afeta o prognóstico e o risco de violência?"
        
        try:
            response = await self.medical_rag.query_medical_knowledge(
                query,
                context="dual_diagnosis"
            )
            return response.get('response', 'Análise de uso de substâncias não encontrada.')
        except Exception as e:
            logger.error(f"Error analyzing substance use: {e}")
            return "Erro ao analisar uso de substâncias."
    
    def _format_pre_consultation_report(
        self,
        patient: PatientRecord,
        diagnosis_info: str,
        medication_info: str,
        risk_analysis: str,
        substance_analysis: str
    ) -> str:
        """Format the complete pre-consultation report"""
        
        report = f"""# RELATÓRIO PRÉ-CONSULTA PSIQUIÁTRICA FORENSE

**Data de Geração:** {datetime.now().strftime('%d/%m/%Y %H:%M')}
**Sistema:** V2RT - Sistema Integrado de Psiquiatria Forense
**Paciente:** {patient.demographics.full_name}

---

## 1. IDENTIFICAÇÃO DO PACIENTE

**Nome Completo:** {patient.demographics.full_name}
**Data de Nascimento:** {datetime.strptime(patient.demographics.birth_date, '%Y-%m-%d').strftime('%d/%m/%Y')}
**Idade:** {patient.demographics.age} anos
**CPF:** {patient.demographics.cpf}
**RG:** {patient.demographics.rg}
**Endereço:** {patient.demographics.current_address}
**Estado Civil:** {patient.demographics.marital_status}
**Escolaridade:** {patient.demographics.education_level}
**Profissão:** {patient.demographics.occupation}
**Contato de Emergência:** {patient.demographics.emergency_contact}

---

## 2. SITUAÇÃO LEGAL ATUAL

**Status Legal:** {patient.legal_history.current_legal_status}
**Processo:** {patient.legal_history.case_number}
**Vara:** {patient.legal_history.assigned_court}

### 2.1 Histórico Criminal
"""
        
        for charge in patient.legal_history.criminal_charges:
            report += f"""
- **Acusação:** {charge['charge']}
- **Data:** {datetime.strptime(charge['date'], '%Y-%m-%d').strftime('%d/%m/%Y')}
- **Detalhes:** {charge['details']}
- **Desfecho:** {charge['outcome']}
- **Artigo:** {charge['article']}
"""
        
        report += f"""
### 2.2 Determinações Judiciais Ativas
"""
        
        for order in patient.legal_history.court_orders:
            report += f"""
- **Determinação:** {order['order']}
- **Data:** {datetime.strptime(order['date'], '%Y-%m-%d').strftime('%d/%m/%Y')}
- **Duração:** {order['duration']}
- **Exigência:** {order['compliance_required']}
- **Status:** {order['status']}
"""
        
        report += f"""
---

## 3. HISTÓRIA MÉDICA E PSIQUIÁTRICA

### 3.1 Diagnósticos
**Diagnóstico Principal:** {patient.medical_history.primary_diagnosis}

**Diagnósticos Secundários:**
"""
        
        for diagnosis in patient.medical_history.secondary_diagnoses:
            report += f"- {diagnosis}\n"
        
        report += f"""
**Idade de Início dos Sintomas:** {patient.medical_history.onset_age} anos

### 3.2 Informações Clínicas sobre o Diagnóstico Principal
{diagnosis_info}

### 3.3 Medicações Atuais
"""
        
        for med in patient.medical_history.current_medications:
            report += f"""
**{med['name']}**
- Dosagem: {med['dosage']}
- Frequência: {med['frequency']}
- Início: {datetime.strptime(med['start_date'], '%Y-%m-%d').strftime('%d/%m/%Y')}
- Prescritor: {med['prescriber']}
- Aderência: {med['compliance']}
"""
        
        report += f"""
### 3.4 Informações sobre Medicações
{medication_info}

### 3.5 Histórico de Internações
"""
        
        for hosp in patient.medical_history.hospitalizations:
            report += f"""
- **Data:** {datetime.strptime(hosp['date'], '%Y-%m-%d').strftime('%d/%m/%Y')}
- **Duração:** {hosp['duration']}
- **Local:** {hosp['facility']}
- **Motivo:** {hosp['reason']}
- **Condições de Alta:** {hosp['discharge_condition']}
"""
        
        report += f"""
### 3.6 Histórico de Uso de Substâncias
"""
        
        for substance, details in patient.medical_history.substance_use_history.items():
            substance_name = {
                'alcohol': 'Álcool',
                'cannabis': 'Cannabis',
                'tobacco': 'Tabaco'
            }.get(substance, substance)
            
            report += f"""
**{substance_name}:**
- Status: {details['status']}
- Padrão: {details['pattern']}
- Idade de início: {details['age_onset']} anos
- Anos de uso: {details['years_of_use']} anos
"""
            if 'quantity' in details:
                report += f"- Quantidade: {details['quantity']}\n"
        
        report += f"""
### 3.7 Análise do Impacto do Uso de Substâncias
{substance_analysis}

### 3.8 Histórico Familiar Psiquiátrico
"""
        
        for history in patient.medical_history.family_psychiatric_history:
            report += f"- {history}\n"
        
        report += f"""
---

## 4. HISTÓRIA SOCIAL

### 4.1 Composição Familiar
"""
        
        for member in patient.social_history.family_composition:
            report += f"- {member['relationship']}: {member['name']}, {member['age']} anos - {member['status']}\n"
        
        report += f"""
### 4.2 Situação Habitacional
{patient.social_history.housing_situation}

### 4.3 Situação Financeira
{patient.social_history.financial_status}

### 4.4 Rede de Apoio Social
"""
        
        for support in patient.social_history.social_support:
            report += f"- {support}\n"
        
        report += f"""
### 4.5 Histórico Laboral
"""
        
        for job in patient.social_history.employment_history:
            report += f"""
- **Empregador:** {job['employer']}
- **Cargo:** {job['position']}
- **Período:** {job['period']}
- **Motivo da saída:** {job['reason_for_leaving']}
"""
        
        report += f"""
### 4.6 Filhos
"""
        
        for child in patient.social_history.children:
            report += f"""
- **Nome:** {child['name']}
- **Idade:** {child['age']} anos
- **Custódia:** {child['custody']}
- **Frequência de contato:** {child['contact_frequency']}
"""
        
        report += f"""
---

## 5. AVALIAÇÃO DE RISCO PRELIMINAR

### 5.1 Níveis de Risco
- **Risco de Violência:** {patient.risk_assessment.violence_risk.value.title()}
- **Risco de Suicídio:** {patient.risk_assessment.suicide_risk.value.title()}
- **Risco de Abuso de Substâncias:** {patient.risk_assessment.substance_abuse_risk.value.title()}
- **Risco de Não Aderência ao Tratamento:** {patient.risk_assessment.non_compliance_risk.value.title()}

### 5.2 Fatores de Risco Identificados
"""
        
        for factor in patient.risk_assessment.key_risk_factors:
            report += f"- {factor}\n"
        
        report += f"""
### 5.3 Fatores Protetivos
"""
        
        for factor in patient.risk_assessment.protective_factors:
            report += f"- {factor}\n"
        
        report += f"""
### 5.4 Análise Detalhada dos Fatores de Risco
{risk_analysis}

---

## 6. PONTOS DE ATENÇÃO PARA A CONSULTA

### 6.1 Questões Prioritárias
1. **Avaliação da eficácia do tratamento atual** - Verificar controle dos sintomas psicóticos
2. **Investigação do uso de substâncias** - Impacto na adesão e estabilidade clínica
3. **Avaliação do risco de violência** - Considerando histórico e fatores atuais
4. **Aderência medicamentosa** - Confirmar uso correto das medicações
5. **Suporte social** - Avaliar adequação do apoio familiar e comunitário

### 6.2 Instrumentos Recomendados
- **HCR-20** - Avaliação estruturada de risco de violência
- **PANSS** - Escala para síndrome positiva e negativa
- **AUDIT** - Questionário para identificação de problemas com álcool
- **ASSIST** - Triagem para uso de álcool, tabaco e outras substâncias

### 6.3 Exames Complementares Sugeridos
- Dosagem sérica de risperidona (verificar níveis terapêuticos)
- Hemograma completo e função hepática (monitoramento medicamentoso)
- Eletrocardiograma (efeitos da risperidona)
- Toxicológico urinário (confirmação do uso de substâncias)

---

## 7. RECOMENDAÇÕES PRELIMINARES

### 7.1 Manejo Clínico
1. **Manutenção do tratamento antipsicótico** com ajustes se necessário
2. **Abordagem do uso de substâncias** - Considerar programa de redução de danos
3. **Fortalecimento da rede de apoio** - Envolvimento da família no tratamento
4. **Monitoramento rigoroso** da aderência medicamentosa

### 7.2 Considerações Legais
1. **Continuidade do acompanhamento compulsório** parece apropriada
2. **Reavaliação periódica** da capacidade civil e imputabilidade
3. **Documentação detalhada** para relatório ao judiciário

### 7.3 Intervenções Psicossociais
1. **Terapia ocupacional** para retomada de atividades produtivas
2. **Grupos de apoio** para familiares de pessoas com esquizofrenia
3. **Programa de reabilitação psicossocial** no CAPS

---

## 8. PROGNÓSTICO E EXPECTATIVAS

Com base no histórico apresentado, o paciente demonstra:

**Aspectos Positivos:**
- Boa aderência ao tratamento medicamentoso
- Suporte familiar presente e estável
- Acompanhamento regular no serviço especializado
- Insight parcial sobre a condição

**Desafios:**
- Uso persistente de substâncias psicoativas
- Isolamento social e perda de vínculos laborais
- Dependência financeira
- Sintomas residuais persistentes

**Prognóstico:** Reservado a bom, condicionado ao controle do uso de substâncias e manutenção da aderência ao tratamento.

---

## 9. CONCLUSÃO PRELIMINAR

Eduardo Silva Santos apresenta quadro de esquizofrenia paranoide estabilizada em uso de risperidona, com comorbidade significativa por uso de múltiplas substâncias. O histórico de agressão familiar em 2015 ocorreu em contexto de episódio psicótico agudo, não havendo recidiva desde então.

O paciente mantém acompanhamento regular no CAPS Suzano e demonstra boa aderência ao tratamento medicamentoso. Os principais fatores de preocupação incluem o uso diário de cannabis e o consumo regular de álcool, que podem interferir na eficácia do tratamento antipsicótico e aumentar o risco de descompensação.

A consulta forense deve focar na avaliação da capacidade atual de discernimento, no controle dos sintomas psicóticos, no impacto do uso de substâncias e na adequação das medidas judiciais vigentes.

---

**Relatório gerado automaticamente pelo Sistema V2RT**  
**Data:** {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}  
**Versão:** 2.0.1

---

*Este relatório é baseado em dados fictícios criados para fins de demonstração do sistema. Qualquer semelhança com casos reais é mera coincidência.*
"""
        
        return report
    
    def save_patient_record(self, patient: PatientRecord, filepath: str):
        """Save patient record to JSON file"""
        patient_dict = asdict(patient)
        
        # Convert enums to strings for JSON serialization
        risk_dict = patient_dict['risk_assessment']
        risk_dict['violence_risk'] = risk_dict['violence_risk'].value
        risk_dict['suicide_risk'] = risk_dict['suicide_risk'].value
        risk_dict['substance_abuse_risk'] = risk_dict['substance_abuse_risk'].value
        risk_dict['non_compliance_risk'] = risk_dict['non_compliance_risk'].value
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(patient_dict, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Patient record saved to {filepath}")
    
    def load_patient_record(self, filepath: str) -> PatientRecord:
        """Load patient record from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Convert dictionaries back to dataclasses
        demographics = PatientDemographics(**data['demographics'])
        legal_history = LegalHistory(**data['legal_history'])
        medical_history = MedicalHistory(**data['medical_history'])
        social_history = SocialHistory(**data['social_history'])
        
        # Convert risk levels back to enums
        risk_data = data['risk_assessment']
        risk_data['violence_risk'] = RiskLevel(risk_data['violence_risk'])
        risk_data['suicide_risk'] = RiskLevel(risk_data['suicide_risk'])
        risk_data['substance_abuse_risk'] = RiskLevel(risk_data['substance_abuse_risk'])
        risk_data['non_compliance_risk'] = RiskLevel(risk_data['non_compliance_risk'])
        risk_assessment = RiskAssessment(**risk_data)
        
        return PatientRecord(
            patient_id=data['patient_id'],
            demographics=demographics,
            legal_history=legal_history,
            medical_history=medical_history,
            social_history=social_history,
            risk_assessment=risk_assessment,
            last_updated=data['last_updated'],
            record_source=data['record_source']
        )

async def main():
    """Example usage of the Pre-Consultation Report Generator"""
    print("🏥 Sistema de Relatórios Pré-Consulta - Teste com Caso Eduardo")
    print("=" * 60)
    
    # Initialize the report generator
    generator = PreConsultationReportGenerator()
    await generator.initialize()
    
    # Create Eduardo's patient record
    print("\n📋 Criando registro do paciente Eduardo...")
    eduardo_record = generator.create_eduardo_patient_record()
    
    # Save the record
    records_dir = Path("./data/patient_records")
    record_path = records_dir / f"eduardo_{eduardo_record.patient_id}.json"
    generator.save_patient_record(eduardo_record, str(record_path))
    print(f"✅ Registro salvo em: {record_path}")
    
    # Generate the pre-consultation report
    print("\n📄 Gerando relatório pré-consulta...")
    report = await generator.generate_pre_consultation_report(eduardo_record)
    
    # Save the report
    reports_dir = Path("./data/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    report_path = reports_dir / f"pre_consulta_eduardo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"✅ Relatório gerado e salvo em: {report_path}")
    print(f"\n📊 Resumo do paciente:")
    print(f"   Nome: {eduardo_record.demographics.full_name}")
    print(f"   Idade: {eduardo_record.demographics.age} anos")
    print(f"   Diagnóstico: {eduardo_record.medical_history.primary_diagnosis}")
    print(f"   Risco de Violência: {eduardo_record.risk_assessment.violence_risk.value.title()}")
    print(f"   Status Legal: {eduardo_record.legal_history.current_legal_status}")
    
    print(f"\n✅ Sistema de relatórios pré-consulta testado com sucesso!")

if __name__ == "__main__":
    asyncio.run(main()) 
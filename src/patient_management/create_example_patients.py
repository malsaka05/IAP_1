#!/usr/bin/env python3
"""
Create Example Patient Records
Generates multiple fictional patient records with varying risk profiles
for demonstrating the pre-consultation report system
"""

import asyncio
import sys
from pathlib import Path
from datetime import datetime, timedelta
import uuid

# Add src to path (we're in src/patient_management/)
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

from pre_consultation_system import (
    PreConsultationReportGenerator, 
    PatientRecord, 
    PatientDemographics,
    LegalHistory,
    MedicalHistory,
    SocialHistory,
    RiskAssessment,
    RiskLevel
)

def create_high_risk_patient() -> PatientRecord:
    """Create a high-risk patient profile"""
    
    demographics = PatientDemographics(
        full_name="Carlos Roberto Lima",
        birth_date="1985-09-22",
        age=38,
        gender="Masculino",
        marital_status="Divorciado",
        education_level="Ensino Médio Incompleto",
        occupation="Desempregado",
        current_address="Rua Santos Dumont, 456 - Jardim Paulista, São Paulo/SP",
        emergency_contact="José Lima (irmão) - (11) 98888-5555",
        cpf="987.654.321-00",
        rg="98.765.432-1"
    )
    
    legal_history = LegalHistory(
        criminal_charges=[
            {
                "charge": "Ameaça e lesão corporal grave",
                "date": "2023-01-15",
                "details": "Agressão a vizinho durante episódio psicótico",
                "outcome": "Processo em andamento",
                "article": "Art. 147 c/c Art. 129, §1º do CP"
            },
            {
                "charge": "Porte ilegal de arma",
                "date": "2021-08-20",
                "details": "Encontrado com faca durante abordagem policial",
                "outcome": "Condenado a medida de segurança",
                "article": "Art. 19 da Lei 10.826/03"
            }
        ],
        court_orders=[
            {
                "order": "Internação compulsória e medida de segurança",
                "court": "1ª Vara de Execuções Criminais de São Paulo",
                "date": "2023-02-10",
                "duration": "Indeterminado",
                "compliance_required": "Internação em Hospital de Custódia",
                "status": "Ativo"
            }
        ],
        previous_incarcerations=[
            {
                "facility": "Casa de Detenção de São Paulo",
                "period": "2021-08-2022-01",
                "reason": "Prisão preventiva"
            }
        ],
        parole_status="Em medida de segurança",
        current_legal_status="Internação compulsória com medida de segurança",
        assigned_court="1ª Vara de Execuções Criminais de São Paulo",
        case_number="0005678-90.2023.8.26.0001"
    )
    
    medical_history = MedicalHistory(
        primary_diagnosis="F20.9 - Esquizofrenia Não Especificada",
        secondary_diagnoses=[
            "F60.2 - Transtorno de Personalidade Antissocial",
            "F10.2 - Síndrome de dependência do álcool",
            "F14.2 - Síndrome de dependência de cocaína"
        ],
        onset_age=19,
        hospitalizations=[
            {
                "date": "2023-02-15",
                "duration": "30 dias",
                "facility": "Hospital de Custódia de Franco da Rocha",
                "reason": "Internação compulsória pós-episódio violento",
                "discharge_condition": "Estável, permanência necessária"
            },
            {
                "date": "2021-09-01",
                "duration": "15 dias",
                "facility": "Hospital das Clínicas - Emergência Psiquiátrica",
                "reason": "Episódio psicótico agudo com heteroagressividade",
                "discharge_condition": "Transferido para custódia"
            }
        ],
        current_medications=[
            {
                "name": "Haloperidol",
                "dosage": "10mg/dia",
                "frequency": "2x ao dia",
                "start_date": "2023-02-20",
                "prescriber": "Dr. Roberto Silva - Hospital de Custódia",
                "compliance": "Administração supervisionada"
            },
            {
                "name": "Prometazina",
                "dosage": "25mg/dia",
                "frequency": "1x ao dia (noite)",
                "start_date": "2023-02-20",
                "prescriber": "Dr. Roberto Silva - Hospital de Custódia",
                "compliance": "Administração supervisionada"
            }
        ],
        substance_use_history={
            "alcohol": {
                "status": "Histórico de abuso",
                "pattern": "Uso compulsivo diário",
                "quantity": "1 garrafa de cachaça por dia",
                "age_onset": 15,
                "years_of_use": 20
            },
            "cocaine": {
                "status": "Histórico de dependência",
                "pattern": "Uso em binges",
                "age_onset": 20,
                "years_of_use": 15
            },
            "tobacco": {
                "status": "Uso ativo",
                "pattern": "2 maços por dia",
                "age_onset": 14,
                "years_of_use": 24
            }
        },
        family_psychiatric_history=[
            "Pai com transtorno bipolar",
            "Irmão com dependência de álcool",
            "Histórico familiar de comportamento violento"
        ],
        previous_treatments=[
            {
                "period": "2019-2021",
                "location": "CAPS AD São Paulo",
                "type": "Tratamento para dependência química",
                "outcome": "Abandono do tratamento"
            },
            {
                "period": "2021-2023",
                "location": "Hospital de Custódia Franco da Rocha",
                "type": "Tratamento involuntário",
                "outcome": "Estabilização parcial em ambiente controlado"
            }
        ]
    )
    
    social_history = SocialHistory(
        family_composition=[
            {
                "relationship": "Irmão",
                "name": "José Lima",
                "age": "41",
                "status": "Único contato familiar, relação distante"
            }
        ],
        employment_history=[
            {
                "employer": "Construção Civil (informal)",
                "position": "Servente",
                "period": "2018-2019",
                "reason_for_leaving": "Comportamento agressivo"
            }
        ],
        housing_situation="Sem moradia fixa antes da internação",
        financial_status="Sem renda, dependente do sistema público",
        social_support=[
            "Hospital de Custódia (único suporte atual)",
            "Irmão (contato mínimo)"
        ],
        relationship_history=[
            {
                "type": "Casamento",
                "duration": "2010-2018",
                "partner_name": "Sandra Lima",
                "reason_for_end": "Violência doméstica e uso de drogas"
            }
        ],
        children=[
            {
                "name": "Pedro Lima",
                "age": 12,
                "relationship": "Filho",
                "custody": "Ex-esposa",
                "contact_frequency": "Sem contato desde 2019"
            }
        ]
    )
    
    risk_assessment = RiskAssessment(
        violence_risk=RiskLevel.VERY_HIGH,
        suicide_risk=RiskLevel.MODERATE,
        substance_abuse_risk=RiskLevel.VERY_HIGH,
        non_compliance_risk=RiskLevel.HIGH,
        key_risk_factors=[
            "Múltiplos episódios de violência",
            "Transtorno de personalidade antissocial",
            "Histórico de uso de múltiplas substâncias",
            "Isolamento social severo",
            "Falta de insight sobre a doença",
            "Episódios psicóticos com comando alucinatório",
            "Histórico de porte de arma",
            "Instabilidade habitacional"
        ],
        protective_factors=[
            "Ambiente controlado (internação)",
            "Administração supervisionada de medicação",
            "Ausência de acesso a substâncias",
            "Monitoramento constante"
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
        record_source="Hospital de Custódia Franco da Rocha"
    )

def create_low_risk_patient() -> PatientRecord:
    """Create a low-risk patient profile"""
    
    demographics = PatientDemographics(
        full_name="Ana Maria Santos",
        birth_date="1990-03-15",
        age=33,
        gender="Feminino",
        marital_status="Casada",
        education_level="Superior Completo",
        occupation="Professora (licença médica)",
        current_address="Rua das Palmeiras, 789 - Vila Madalena, São Paulo/SP",
        emergency_contact="João Santos (esposo) - (11) 97777-8888",
        cpf="456.789.123-45",
        rg="45.678.912-3"
    )
    
    legal_history = LegalHistory(
        criminal_charges=[],
        court_orders=[],
        previous_incarcerations=[],
        parole_status=None,
        current_legal_status="Sem pendências legais",
        assigned_court="N/A",
        case_number="N/A"
    )
    
    medical_history = MedicalHistory(
        primary_diagnosis="F33.2 - Transtorno Depressivo Recorrente, Episódio Atual Grave",
        secondary_diagnoses=[
            "F41.1 - Transtorno de Ansiedade Generalizada"
        ],
        onset_age=25,
        hospitalizations=[
            {
                "date": "2022-11-10",
                "duration": "10 dias",
                "facility": "Hospital Albert Einstein - Unidade Psiquiátrica",
                "reason": "Episódio depressivo grave com ideação suicida",
                "discharge_condition": "Estável, acompanhamento ambulatorial"
            }
        ],
        current_medications=[
            {
                "name": "Escitalopram",
                "dosage": "20mg/dia",
                "frequency": "1x ao dia (manhã)",
                "start_date": "2022-11-15",
                "prescriber": "Dra. Maria Fernanda - Clínica particular",
                "compliance": "Excelente aderência"
            },
            {
                "name": "Quetiapina",
                "dosage": "50mg/dia",
                "frequency": "1x ao dia (noite)",
                "start_date": "2022-11-15",
                "prescriber": "Dra. Maria Fernanda - Clínica particular",
                "compliance": "Excelente aderência"
            }
        ],
        substance_use_history={
            "alcohol": {
                "status": "Uso social ocasional",
                "pattern": "Festas e eventos sociais",
                "quantity": "1-2 taças de vinho esporadicamente",
                "age_onset": 21,
                "years_of_use": 12
            }
        },
        family_psychiatric_history=[
            "Mãe com transtorno de ansiedade",
            "Avô materno com episódios depressivos"
        ],
        previous_treatments=[
            {
                "period": "2020-2022",
                "location": "Clínica Particular - Dra. Maria Fernanda",
                "type": "Psicoterapia e acompanhamento psiquiátrico",
                "outcome": "Boa evolução até episódio atual"
            }
        ]
    )
    
    social_history = SocialHistory(
        family_composition=[
            {
                "relationship": "Esposo",
                "name": "João Santos",
                "age": "35",
                "status": "Engenheiro, muito suportivo"
            },
            {
                "relationship": "Filha",
                "name": "Clara Santos",
                "age": "8",
                "status": "Estudante, relação próxima"
            }
        ],
        employment_history=[
            {
                "employer": "Escola Estadual Professor Silva",
                "position": "Professora de Português",
                "period": "2015-presente",
                "reason_for_leaving": "Em licença médica"
            }
        ],
        housing_situation="Casa própria com família",
        financial_status="Classe média alta, estável",
        social_support=[
            "Esposo (suporte principal)",
            "Filha",
            "Pais (muito presentes)",
            "Irmãos e cunhados",
            "Colegas de trabalho",
            "Psicóloga particular"
        ],
        relationship_history=[
            {
                "type": "Casamento",
                "duration": "2012-presente",
                "partner_name": "João Santos",
                "reason_for_end": "N/A - relacionamento estável"
            }
        ],
        children=[
            {
                "name": "Clara Santos",
                "age": 8,
                "relationship": "Filha",
                "custody": "Ambos os pais",
                "contact_frequency": "Diário"
            }
        ]
    )
    
    risk_assessment = RiskAssessment(
        violence_risk=RiskLevel.LOW,
        suicide_risk=RiskLevel.MODERATE,
        substance_abuse_risk=RiskLevel.LOW,
        non_compliance_risk=RiskLevel.LOW,
        key_risk_factors=[
            "Episódio depressivo grave atual",
            "Histórico de ideação suicida",
            "Perfeccionismo e autocobrança excessiva",
            "Estresse profissional"
        ],
        protective_factors=[
            "Excelente rede de apoio familiar",
            "Boa aderência ao tratamento",
            "Insight preservado sobre a doença",
            "Estabilidade financeira",
            "Acesso a tratamento de qualidade",
            "Relacionamento conjugal sólido",
            "Vínculo forte com a filha",
            "Ausência de uso problemático de substâncias"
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
        record_source="Clínica Particular - Dra. Maria Fernanda"
    )

async def main():
    """Create example patients and generate their reports"""
    print("👥 Criando Pacientes Exemplo para Sistema de Relatórios")
    print("=" * 60)
    
    # Initialize the system
    generator = PreConsultationReportGenerator()
    await generator.initialize()
    
    # Create different patient profiles
    patients = [
        # Eduardo removed - use actual patient JSON files instead of hardcoded data
        ("Carlos (Alto Risco)", create_high_risk_patient()),
        ("Ana (Baixo Risco)", create_low_risk_patient())
    ]
    
    for name, patient in patients:
        print(f"\n📋 Processando paciente: {name}")
        
        # Save patient record
        records_dir = Path("./data/patient_records")
        record_path = records_dir / f"{patient.demographics.full_name.lower().replace(' ', '_')}_{patient.patient_id[:8]}.json"
        generator.save_patient_record(patient, str(record_path))
        
        # Generate report
        report = await generator.generate_pre_consultation_report(patient)
        
        # Save report
        reports_dir = Path("./data/reports")
        report_path = reports_dir / f"pre_consulta_{patient.demographics.full_name.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"✅ Relatório gerado: {report_path}")
        print(f"   Risco de Violência: {patient.risk_assessment.violence_risk.value.title()}")
        print(f"   Diagnóstico: {patient.medical_history.primary_diagnosis}")
        print(f"   Status Legal: {patient.legal_history.current_legal_status}")
    
    print(f"\n🎉 Todos os pacientes exemplo foram criados com sucesso!")
    print(f"\n📊 Resumo dos Perfis Criados:")
    print(f"   • Eduardo: Risco moderado, esquizofrenia com uso de substâncias")
    print(f"   • Carlos: Risco muito alto, múltiplos episódios violentos")
    print(f"   • Ana: Risco baixo, depressão com boa rede de apoio")
    
    print(f"\n📁 Arquivos salvos em:")
    print(f"   Registros: ./data/patient_records/")
    print(f"   Relatórios: ./data/reports/")

if __name__ == "__main__":
    asyncio.run(main()) 
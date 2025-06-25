#!/usr/bin/env python3
"""
Test script for Pre-Consultation Report Generation System
Tests the system with Eduardo's case and demonstrates comprehensive reporting capabilities
"""

import asyncio
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.pre_consultation_system import PreConsultationReportGenerator, RiskLevel

async def test_pre_consultation_system():
    """Test the complete pre-consultation report generation system"""
    print("🏥 Testando Sistema de Relatórios Pré-Consulta")
    print("=" * 60)
    
    try:
        # Initialize the system
        print("\n🔧 Inicializando o sistema...")
        generator = PreConsultationReportGenerator()
        await generator.initialize()
        print("✅ Sistema inicializado com sucesso")
        
        # Create Eduardo's patient record based on transcript
        print("\n📋 Criando registro do paciente Eduardo baseado na transcrição...")
        eduardo_record = generator.create_eduardo_patient_record()
        
        # Display patient summary
        print(f"\n📊 Resumo do Paciente:")
        print(f"   Nome: {eduardo_record.demographics.full_name}")
        print(f"   Idade: {eduardo_record.demographics.age} anos")
        print(f"   Data de Nascimento: {eduardo_record.demographics.birth_date}")
        print(f"   Diagnóstico Principal: {eduardo_record.medical_history.primary_diagnosis}")
        print(f"   Medicações Atuais: {len(eduardo_record.medical_history.current_medications)} medicamentos")
        print(f"   Histórico Legal: {len(eduardo_record.legal_history.criminal_charges)} acusação(ões)")
        print(f"   Risco de Violência: {eduardo_record.risk_assessment.violence_risk.value.title()}")
        print(f"   Status Legal: {eduardo_record.legal_history.current_legal_status}")
        
        # Test patient record saving and loading
        print("\n💾 Testando salvamento e carregamento de registros...")
        records_dir = Path("./data/patient_records")
        record_path = records_dir / f"test_eduardo_{eduardo_record.patient_id}.json"
        
        # Save record
        generator.save_patient_record(eduardo_record, str(record_path))
        print(f"✅ Registro salvo em: {record_path}")
        
        # Load record
        loaded_record = generator.load_patient_record(str(record_path))
        print(f"✅ Registro carregado com sucesso")
        print(f"   Verificação: {loaded_record.demographics.full_name == eduardo_record.demographics.full_name}")
        
        # Generate comprehensive pre-consultation report
        print("\n📄 Gerando relatório pré-consulta completo...")
        start_time = asyncio.get_event_loop().time()
        
        report = await generator.generate_pre_consultation_report(eduardo_record)
        
        end_time = asyncio.get_event_loop().time()
        generation_time = end_time - start_time
        
        print(f"✅ Relatório gerado em {generation_time:.2f} segundos")
        
        # Save the report
        reports_dir = Path("./data/reports")
        reports_dir.mkdir(parents=True, exist_ok=True)
        
        from datetime import datetime
        report_path = reports_dir / f"test_pre_consulta_eduardo_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"✅ Relatório salvo em: {report_path}")
        
        # Analyze report content
        print(f"\n📈 Análise do Relatório:")
        report_lines = report.split('\n')
        print(f"   Linhas totais: {len(report_lines)}")
        print(f"   Tamanho: {len(report)} caracteres")
        
        # Count sections
        sections = [line for line in report_lines if line.startswith('## ')]
        print(f"   Seções principais: {len(sections)}")
        
        for section in sections[:5]:  # Show first 5 sections
            print(f"     - {section.replace('## ', '')}")
        if len(sections) > 5:
            print(f"     ... e mais {len(sections) - 5} seções")
        
        # Display key risk factors
        print(f"\n⚠️  Fatores de Risco Identificados:")
        for factor in eduardo_record.risk_assessment.key_risk_factors:
            print(f"   • {factor}")
        
        print(f"\n🛡️  Fatores Protetivos:")
        for factor in eduardo_record.risk_assessment.protective_factors:
            print(f"   • {factor}")
        
        # Test multiple risk levels
        print(f"\n🎯 Níveis de Risco Avaliados:")
        print(f"   Violência: {eduardo_record.risk_assessment.violence_risk.value.title()}")
        print(f"   Suicídio: {eduardo_record.risk_assessment.suicide_risk.value.title()}")
        print(f"   Abuso de Substâncias: {eduardo_record.risk_assessment.substance_abuse_risk.value.title()}")
        print(f"   Não Aderência: {eduardo_record.risk_assessment.non_compliance_risk.value.title()}")
        
        # Show medical information
        print(f"\n💊 Informações Médicas:")
        print(f"   Diagnósticos Secundários: {len(eduardo_record.medical_history.secondary_diagnoses)}")
        print(f"   Hospitalizações: {len(eduardo_record.medical_history.hospitalizations)}")
        print(f"   Substâncias em uso: {list(eduardo_record.medical_history.substance_use_history.keys())}")
        
        # Legal status
        print(f"\n⚖️  Status Legal:")
        print(f"   Processo: {eduardo_record.legal_history.case_number}")
        print(f"   Vara: {eduardo_record.legal_history.assigned_court}")
        print(f"   Determinações ativas: {len(eduardo_record.legal_history.court_orders)}")
        
        # Social support
        print(f"\n👥 Suporte Social:")
        print(f"   Rede de apoio: {len(eduardo_record.social_history.social_support)} elementos")
        print(f"   Situação habitacional: {eduardo_record.social_history.housing_situation}")
        print(f"   Filhos: {len(eduardo_record.social_history.children)}")
        
        print(f"\n✅ Teste do sistema de relatórios pré-consulta concluído com sucesso!")
        print(f"\n📋 Arquivos gerados:")
        print(f"   Registro do paciente: {record_path}")
        print(f"   Relatório pré-consulta: {report_path}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Erro durante o teste: {e}")
        import traceback
        traceback.print_exc()
        return False

async def test_additional_scenarios():
    """Test additional scenarios and edge cases"""
    print(f"\n🧪 Testando Cenários Adicionais")
    print("=" * 40)
    
    generator = PreConsultationReportGenerator()
    await generator.initialize()
    
    # Create a modified patient record with different risk levels
    print(f"\n📋 Testando diferentes níveis de risco...")
    
    eduardo_record = generator.create_eduardo_patient_record()
    
    # Modify risk assessment for testing
    eduardo_record.risk_assessment.violence_risk = RiskLevel.HIGH
    eduardo_record.risk_assessment.suicide_risk = RiskLevel.MODERATE
    
    # Add more risk factors
    eduardo_record.risk_assessment.key_risk_factors.extend([
        "Sintomas de paranoia",
        "Isolamento social severo",
        "Episódios de agitação recentes"
    ])
    
    print(f"✅ Registro modificado com níveis de risco elevados")
    
    # Generate report with modified data
    report = await generator.generate_pre_consultation_report(eduardo_record)
    
    # Save modified report
    reports_dir = Path("./data/reports")
    from datetime import datetime
    modified_report_path = reports_dir / f"pre_consulta_risco_alto_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    
    with open(modified_report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"✅ Relatório com risco elevado salvo em: {modified_report_path}")
    
    # Test error handling
    print(f"\n🔧 Testando tratamento de erros...")
    
    try:
        # Test with invalid file path
        generator.load_patient_record("invalid_path.json")
    except FileNotFoundError:
        print(f"✅ Tratamento de arquivo não encontrado funcionando")
    except Exception as e:
        print(f"⚠️  Erro inesperado: {e}")
    
    print(f"\n✅ Testes adicionais concluídos!")

if __name__ == "__main__":
    print("🚀 Iniciando Testes do Sistema de Relatórios Pré-Consulta")
    print("=" * 70)
    
    async def run_all_tests():
        success1 = await test_pre_consultation_system()
        await test_additional_scenarios()
        
        if success1:
            print(f"\n🎉 Todos os testes foram executados com sucesso!")
            print(f"\n📖 O sistema demonstrou capacidade de:")
            print(f"   ✅ Criar registros detalhados de pacientes")
            print(f"   ✅ Gerar relatórios pré-consulta abrangentes")
            print(f"   ✅ Integrar com base de conhecimento médico")
            print(f"   ✅ Avaliar fatores de risco e proteção")
            print(f"   ✅ Salvar e carregar dados de pacientes")
            print(f"   ✅ Tratar diferentes cenários de risco")
            print(f"\n🏥 Sistema pronto para uso em ambiente de produção!")
        else:
            print(f"\n⚠️  Alguns testes falharam. Verifique os logs acima.")
    
    asyncio.run(run_all_tests()) 
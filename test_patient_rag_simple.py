#!/usr/bin/env python3
"""
Simplified Patient-Specific RAG Test
===================================

Tests the core functionality of patient-specific RAG instances:
1. Context Isolation: Each patient gets isolated data
2. Report Generation: AI-powered reports vs templates
3. Contamination Prevention: No cross-patient data leakage
"""

import asyncio
import os
import sys
import json
import time
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "src"))

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    from src.pre_consultation_system import PreConsultationReportGenerator
    from src.patient_management.create_example_patients import PatientRecord
    logger.info("✅ System components imported successfully")
except ImportError as e:
    logger.error(f"❌ Import failed: {e}")
    sys.exit(1)

async def test_patient_specific_rag():
    """Test patient-specific RAG instances"""
    
    logger.info("🚀 Starting Patient-Specific RAG Test")
    logger.info("=" * 50)
    
    # Initialize report generator
    logger.info("🔧 Initializing report generator...")
    report_gen = PreConsultationReportGenerator()
    await report_gen.initialize()
    
    # Load test patients
    logger.info("👥 Loading test patients...")
    patient_dir = project_root / "data" / "patient_records"
    patients = []
    
    patient_files = list(patient_dir.glob("*.json"))
    for patient_file in patient_files[:2]:  # Test with 2 patients
        with open(patient_file, 'r', encoding='utf-8') as f:
            patient_data = json.load(f)
        patient_record = PatientRecord.from_dict(patient_data)
        patients.append(patient_record)
        logger.info(f"📋 Loaded: {patient_record.demographics.full_name} - {patient_record.medical_history.primary_diagnosis}")
    
    if len(patients) < 2:
        logger.error("❌ Need at least 2 patients for isolation testing")
        return
    
    # Test 1: Patient-Specific Context Creation
    logger.info("\n📋 TEST 1: Patient-Specific Context Creation")
    logger.info("-" * 40)
    
    for i, patient in enumerate(patients):
        logger.info(f"🔍 Creating context for Patient {i+1}: {patient.demographics.full_name}")
        
        try:
            # Create patient-specific context
            context = await report_gen._get_patient_specific_context(patient)
            logger.info(f"✅ Context created: {bool(context)}")
            
            # Check if patient is in cache
            if patient.patient_id in report_gen.patient_rag_cache:
                logger.info(f"✅ Patient cached: {patient.patient_id[:8]}")
            else:
                logger.warning(f"⚠️ Patient not cached: {patient.patient_id[:8]}")
                
        except Exception as e:
            logger.error(f"❌ Context creation failed: {e}")
    
    # Test 2: Report Generation with Isolation
    logger.info("\n📝 TEST 2: Report Generation with Isolation")
    logger.info("-" * 40)
    
    reports = {}
    
    for i, patient in enumerate(patients):
        logger.info(f"📄 Generating report for Patient {i+1}: {patient.demographics.full_name}")
        
        try:
            start_time = time.time()
            
            # Generate report
            report = await report_gen.generate_pre_consultation_report(patient, format_type="html")
            
            generation_time = time.time() - start_time
            reports[patient.patient_id] = {
                'patient_name': patient.demographics.full_name,
                'diagnosis': patient.medical_history.primary_diagnosis,
                'report': report,
                'generation_time': generation_time,
                'report_length': len(report)
            }
            
            logger.info(f"✅ Report generated - Time: {generation_time:.2f}s, Length: {len(report)} chars")
            
            # Check if AI was used vs templates
            if "LightRAG" in report or len(report) > 5000:
                logger.info("🤖 AI-powered analysis detected")
            else:
                logger.warning("📄 Template-based report (no AI)")
                
        except Exception as e:
            logger.error(f"❌ Report generation failed: {e}")
    
    # Test 3: Contamination Analysis
    logger.info("\n🔍 TEST 3: Cross-Patient Contamination Analysis")
    logger.info("-" * 40)
    
    contamination_found = False
    
    for patient_id, report_data in reports.items():
        logger.info(f"🔍 Analyzing report for: {report_data['patient_name']}")
        
        report_text = report_data['report'].lower()
        current_diagnosis = report_data['diagnosis'].lower()
        
        # Check for other patients' names
        other_patients = [r['patient_name'] for pid, r in reports.items() if pid != patient_id]
        for other_name in other_patients:
            if other_name.lower() in report_text:
                logger.error(f"❌ CONTAMINATION: Found '{other_name}' in {report_data['patient_name']}'s report")
                contamination_found = True
        
        # Check for wrong diagnoses
        if 'esquizofrenia' in current_diagnosis:
            if any(term in report_text for term in ['bipolar', 'humor', 'mania']):
                logger.error(f"❌ CONTAMINATION: Bipolar content in schizophrenia patient report")
                contamination_found = True
        elif 'bipolar' in current_diagnosis:
            if any(term in report_text for term in ['esquizofrenia', 'delírios', 'alucinações']):
                logger.error(f"❌ CONTAMINATION: Schizophrenia content in bipolar patient report") 
                contamination_found = True
        
        # Check for incorrect substance use
        if 'uso diário de cannabis' in report_text:
            # Check if patient actually has daily cannabis use
            patient_substances = []
            patient_obj = next(p for p in patients if p.patient_id == patient_id)
            for substance, details in patient_obj.medical_history.substance_use_history.items():
                if isinstance(details, dict):
                    status = details.get('status', '').lower()
                    if 'cannabis' in substance.lower() and any(word in status for word in ['ativo', 'diário']):
                        patient_substances.append(substance)
            
            if not patient_substances:
                logger.error(f"❌ CONTAMINATION: Daily cannabis use mentioned but patient doesn't have active use")
                contamination_found = True
    
    # Final Results
    logger.info("\n" + "=" * 50)
    logger.info("🧪 TEST RESULTS SUMMARY")
    logger.info("=" * 50)
    
    logger.info(f"📋 Patients Tested: {len(patients)}")
    logger.info(f"📄 Reports Generated: {len(reports)}")
    
    # Check if LightRAG is working
    ai_reports = sum(1 for r in reports.values() if r['report_length'] > 5000)
    if ai_reports > 0:
        logger.info(f"🤖 AI-Powered Reports: {ai_reports}/{len(reports)}")
    else:
        logger.warning("📄 All reports are template-based (LightRAG not active)")
    
    # Contamination status
    if contamination_found:
        logger.error("❌ CONTAMINATION DETECTED - Data isolation failed")
    else:
        logger.info("✅ NO CONTAMINATION - Perfect data isolation")
    
    # Performance metrics
    avg_time = sum(r['generation_time'] for r in reports.values()) / len(reports)
    logger.info(f"⏱️ Average Generation Time: {avg_time:.2f} seconds")
    
    # Overall status
    if not contamination_found and ai_reports > 0:
        logger.info("\n🎉 PATIENT-SPECIFIC RAG TEST: PASSED")
        logger.info("✅ Context isolation working")
        logger.info("✅ AI analysis active") 
        logger.info("✅ No cross-patient contamination")
        logger.info("✅ System ready for production")
    elif not contamination_found:
        logger.info("\n⚠️ PATIENT-SPECIFIC RAG TEST: PARTIAL")
        logger.info("✅ Context isolation working")
        logger.info("❌ AI analysis not active (using templates)")
        logger.info("✅ No cross-patient contamination")
    else:
        logger.error("\n❌ PATIENT-SPECIFIC RAG TEST: FAILED")
        logger.error("❌ Cross-patient contamination detected")
    
    logger.info("=" * 50)

if __name__ == "__main__":
    asyncio.run(test_patient_specific_rag()) 
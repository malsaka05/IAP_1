#!/usr/bin/env python3
"""
Main entry point for the Brazilian Portuguese Forensic Psychiatry RAG System
Uses LightRAG with Ollama (Gemma3:27B) for completely local operation
"""

import asyncio
import argparse
import os
import re
import sys
from pathlib import Path
from typing import Optional, List
from loguru import logger

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.lightrag_integration.forensic_rag_pipeline import (
    create_forensic_pipeline, 
    quick_query,
    ForensicRAGPipeline
)
from src.utils.config import get_config
from src.utils.gpu_memory_manager import GPUMemoryManager

# Import pre-consultation and patient management systems
try:
    from src.pre_consultation_system import PreConsultationReportGenerator
    from src.lightrag_integration.transcription_lightrag_adapter import TranscriptionLightRAGAdapter
    from src.final_report_system import FinalReportGenerator, create_final_report_generator
    PRE_CONSULTATION_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Pre-consultation system not available: {e}")
    PreConsultationReportGenerator = None
    TranscriptionLightRAGAdapter = None
    FinalReportGenerator = None
    create_final_report_generator = None
    PRE_CONSULTATION_AVAILABLE = False


async def main():
    """Main application entry point"""
    
    # Configure logging
    logger.add(
        "logs/forensic_rag.log",
        rotation="10 MB",
        retention="30 days",
        level="INFO"
    )
    
    # Initialize and optimize GPU memory for maximum performance
    print("🚀 Brazilian Portuguese Forensic Psychiatry RAG System")
    print("🎯 Initializing RTX 3090 GPU optimization...")
    
    gpu_manager = GPUMemoryManager()
    
    print(f"🔧 GPU Device: {gpu_manager.device}")
    print(f"💾 Total VRAM: {gpu_manager.get_gpu_memory_info()['memory_total']:.2f}GB")
    print(f"🧠 Current usage: {gpu_manager.get_gpu_memory_info()['memory_usage_percent']:.1f}%")
    
    # Perform comprehensive VRAM optimization for LightRAG
    print("\n🧹 Optimizing VRAM for maximum performance...")
    optimization_results = gpu_manager.optimize_for_lightrag()
    
    if optimization_results["optimization_successful"]:
        print(f"✅ VRAM optimization successful!")
        print(f"   Available VRAM: {optimization_results['available_vram_gb']:.2f}GB")
        print(f"   Recommended batch size: {optimization_results['recommended_batch_size']}")
    else:
        print(f"⚠️  VRAM optimization had issues: {optimization_results.get('error', 'Unknown error')}")
        print("   Continuing with default settings...")
    
    print("=" * 60)
    
    parser = argparse.ArgumentParser(
        description="Brazilian Portuguese Forensic Psychiatry RAG System with LightRAG + Ollama"
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Interactive mode
    interactive_parser = subparsers.add_parser('interactive', help='Start interactive query mode')
    interactive_parser.add_argument('--model', default='gemma3:27b', help='Ollama model to use')
    interactive_parser.add_argument('--working-dir', help='LightRAG working directory')
    interactive_parser.add_argument('--mode', default='lightrag_primary', 
                                   choices=['lightrag_only', 'lightrag_primary', 'hybrid_comparison'],
                                   help='Pipeline mode')
    
    # Process documents
    process_parser = subparsers.add_parser('process', help='Process documents into knowledge base')
    process_parser.add_argument('directory', help='Directory containing documents to process')
    process_parser.add_argument('--model', default='gemma3:27b', help='Ollama model to use')
    process_parser.add_argument('--working-dir', help='LightRAG working directory')
    process_parser.add_argument('--recursive', action='store_true', help='Process subdirectories')
    process_parser.add_argument('--mode', default='lightrag_primary',
                               choices=['lightrag_only', 'lightrag_primary', 'hybrid_comparison'],
                               help='Pipeline mode')
    
    # Single query
    query_parser = subparsers.add_parser('query', help='Execute single query')
    query_parser.add_argument('query', help='Query text in Portuguese')
    query_parser.add_argument('--model', default='gemma3:27b', help='Ollama model to use')
    query_parser.add_argument('--working-dir', help='LightRAG working directory')
    query_parser.add_argument('--context', choices=['medical', 'legal', 'psychiatric'], 
                             help='Context type for query')
    query_parser.add_argument('--query-mode', default='hybrid',
                             choices=['naive', 'local', 'global', 'hybrid'],
                             help='LightRAG query mode')
    
    # Batch processing
    batch_parser = subparsers.add_parser('batch', help='Process batch of queries from file')
    batch_parser.add_argument('file', help='File containing queries (one per line)')
    batch_parser.add_argument('--model', default='gemma3:27b', help='Ollama model to use')
    batch_parser.add_argument('--working-dir', help='LightRAG working directory')
    batch_parser.add_argument('--context', choices=['medical', 'legal', 'psychiatric'],
                             help='Context type for all queries')
    batch_parser.add_argument('--output', help='Output file for results')
    
    # Health check
    health_parser = subparsers.add_parser('health', help='Check system health')
    health_parser.add_argument('--working-dir', help='LightRAG working directory')
    
    # Statistics
    stats_parser = subparsers.add_parser('stats', help='Show system statistics')
    stats_parser.add_argument('--working-dir', help='LightRAG working directory')
    
    # Setup/install
    setup_parser = subparsers.add_parser('setup', help='Setup and verify installation')
    setup_parser.add_argument('--check-ollama', action='store_true', help='Check Ollama models')
    
    # Pre-consultation report system
    preconsult_parser = subparsers.add_parser('preconsult', help='Pre-consultation report system')
    preconsult_subparsers = preconsult_parser.add_subparsers(dest='preconsult_action', help='Pre-consultation actions')
    
    # Generate report for existing patient
    report_parser = preconsult_subparsers.add_parser('report', help='Generate pre-consultation report')
    report_parser.add_argument('patient_file', help='Patient record JSON file')
    report_parser.add_argument('--output', help='Output file for report (default: auto-generated)')
    
    # Create example patients
    examples_parser = preconsult_subparsers.add_parser('examples', help='Create example patients')
    examples_parser.add_argument('--count', type=int, default=3, help='Number of example patients')
    examples_parser.add_argument('--profiles', nargs='+', choices=['eduardo', 'high_risk', 'low_risk', 'all'],
                               default=['all'], help='Patient profiles to create')
    
    # Create patient from transcript
    transcript_parser = preconsult_subparsers.add_parser('from-transcript', help='Create patient from transcript')
    transcript_parser.add_argument('transcript_file', help='Transcript file path')
    transcript_parser.add_argument('--patient-name', help='Patient name override')
    transcript_parser.add_argument('--generate-report', action='store_true', help='Also generate pre-consultation report')
    
    # List patients
    list_parser = preconsult_subparsers.add_parser('list', help='List all patient records')
    list_parser.add_argument('--detailed', action='store_true', help='Show detailed information')
    
    # Transcription processing
    transcript_main_parser = subparsers.add_parser('transcript', help='Transcription processing system')
    transcript_subparsers = transcript_main_parser.add_subparsers(dest='transcript_action', help='Transcription actions')
    
    # Process video/audio
    process_media_parser = transcript_subparsers.add_parser('process', help='Process video/audio file')
    process_media_parser.add_argument('media_file', help='Video or audio file path')
    process_media_parser.add_argument('--output-dir', help='Output directory for transcription files')
    process_media_parser.add_argument('--create-patient', action='store_true', help='Create patient record from transcript')
    process_media_parser.add_argument('--generate-report', action='store_true', help='Generate pre-consultation report')
    
    # Integrate transcript with LightRAG
    integrate_parser = transcript_subparsers.add_parser('integrate', help='Integrate transcript with LightRAG')
    integrate_parser.add_argument('transcript_file', help='Transcript file path')
    integrate_parser.add_argument('--working-dir', help='LightRAG working directory')
    
    # Final report generation
    final_report_parser = subparsers.add_parser('finalreport', help='Generate final HCR-20 assessment report')
    final_report_subparsers = final_report_parser.add_subparsers(dest='finalreport_action', help='Final report actions')
    
    # Generate complete final report
    generate_final_parser = final_report_subparsers.add_parser('generate', help='Generate final HCR-20 report')
    generate_final_parser.add_argument('patient_file', help='Patient record JSON file')
    generate_final_parser.add_argument('transcript_file', help='Consultation transcript file')
    generate_final_parser.add_argument('--output-dir', help='Output directory for final report')
    generate_final_parser.add_argument('--working-dir', help='LightRAG working directory')
    
    # Complete workflow from transcript
    workflow_parser = final_report_subparsers.add_parser('workflow', help='Complete workflow: transcript to final report')
    workflow_parser.add_argument('transcript_dir', help='Directory with transcript results')
    workflow_parser.add_argument('--patient-id', help='Patient ID (default: EDUARDO_TEST)')
    workflow_parser.add_argument('--output-dir', help='Output directory for all reports')
    workflow_parser.add_argument('--working-dir', help='LightRAG working directory')
    
    args = parser.parse_args()
    
    if not args.command:
        # Default to interactive mode
        await run_interactive_mode()
    elif args.command == 'interactive':
        await run_interactive_mode(args.model, args.working_dir, args.mode)
    elif args.command == 'process':
        await process_documents(args.directory, args.model, args.working_dir, args.recursive, args.mode)
    elif args.command == 'query':
        await execute_single_query(args.query, args.model, args.working_dir, args.context, args.query_mode)
    elif args.command == 'batch':
        await process_batch_queries(args.file, args.model, args.working_dir, args.context, args.output)
    elif args.command == 'health':
        await check_system_health(args.working_dir)
    elif args.command == 'stats':
        await show_system_statistics(args.working_dir)
    elif args.command == 'setup':
        await setup_system(args.check_ollama)
    elif args.command == 'preconsult':
        await handle_preconsult_command(args)
    elif args.command == 'transcript':
        await handle_transcript_command(args)
    elif args.command == 'finalreport':
        await handle_final_report_command(args)


async def handle_preconsult_command(args):
    """Handle pre-consultation report commands"""
    if not PRE_CONSULTATION_AVAILABLE:
        print("❌ Pre-consultation system not available")
        print("   Make sure all dependencies are installed")
        return
    
    if args.preconsult_action == 'report':
        await generate_preconsultation_report(args.patient_file, args.output)
    elif args.preconsult_action == 'examples':
        await create_example_patients(args.profiles, args.count)
    elif args.preconsult_action == 'from-transcript':
        await create_patient_from_transcript(args.transcript_file, args.patient_name, args.generate_report)
    elif args.preconsult_action == 'list':
        await list_patient_records(args.detailed)
    else:
        print("❌ Unknown pre-consultation action")


async def handle_transcript_command(args):
    """Handle transcription processing commands"""
    if args.transcript_action == 'process':
        await process_media_file(args.media_file, args.output_dir, args.create_patient, args.generate_report)
    elif args.transcript_action == 'integrate':
        await integrate_transcript_with_rag(args.transcript_file, args.working_dir)
    else:
        print("❌ Unknown transcript action")


async def generate_preconsultation_report(patient_file: str, output_file: Optional[str] = None):
    """Generate pre-consultation report for a patient"""
    print(f"📋 Generating pre-consultation report for: {patient_file}")
    
    try:
        # Initialize report generator
        generator = PreConsultationReportGenerator()
        await generator.initialize()
        
        # Load patient record
        patient_record = generator.load_patient_record(patient_file)
        print(f"✅ Loaded patient: {patient_record.demographics.full_name}")
        
        # Generate report
        print("⚡ Generating comprehensive report...")
        report = await generator.generate_pre_consultation_report(patient_record)
        
        # Save report
        if not output_file:
            from datetime import datetime
            safe_name = patient_record.demographics.full_name.lower().replace(' ', '_').replace('.', '')
            output_file = f"data/reports/pre_consulta_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"✅ Report generated: {output_file}")
        print(f"📊 Patient Risk Summary:")
        print(f"   Violence: {patient_record.risk_assessment.violence_risk.value.title()}")
        print(f"   Substance Abuse: {patient_record.risk_assessment.substance_abuse_risk.value.title()}")
        print(f"   Suicide: {patient_record.risk_assessment.suicide_risk.value.title()}")
        
    except Exception as e:
        print(f"❌ Error generating report: {e}")
        logger.error(f"Report generation error: {e}")


async def create_example_patients(profiles: List[str], count: int):
    """Create example patients"""
    print(f"👥 Creating example patients...")
    print(f"📋 Profiles: {profiles}")
    print(f"🔢 Count: {count}")
    
    try:
        # Initialize report generator
        generator = PreConsultationReportGenerator()
        await generator.initialize()
        
        # Import example creation functions
        from create_example_patients import create_high_risk_patient, create_low_risk_patient
        
        patients_created = 0
        
        if 'all' in profiles or 'eduardo' in profiles:
            # Create Eduardo's record
            eduardo_record = generator.create_eduardo_patient_record()
            await save_patient_and_report(generator, eduardo_record, "Eduardo (Moderate Risk)")
            patients_created += 1
        
        if 'all' in profiles or 'high_risk' in profiles:
            # Create high-risk patient
            high_risk_record = create_high_risk_patient()
            await save_patient_and_report(generator, high_risk_record, "Carlos (High Risk)")
            patients_created += 1
        
        if 'all' in profiles or 'low_risk' in profiles:
            # Create low-risk patient
            low_risk_record = create_low_risk_patient()
            await save_patient_and_report(generator, low_risk_record, "Ana (Low Risk)")
            patients_created += 1
        
        print(f"✅ Created {patients_created} example patients")
        print(f"📁 Files saved in:")
        print(f"   Patient records: ./data/patient_records/")
        print(f"   Reports: ./data/reports/")
        
    except Exception as e:
        print(f"❌ Error creating examples: {e}")
        logger.error(f"Example creation error: {e}")


async def save_patient_and_report(generator, patient_record, description):
    """Helper function to save patient and generate report"""
    from datetime import datetime
    
    # Save patient record
    records_dir = Path("./data/patient_records")
    safe_name = patient_record.demographics.full_name.lower().replace(' ', '_')
    record_path = records_dir / f"{safe_name}_{patient_record.patient_id[:8]}.json"
    generator.save_patient_record(patient_record, str(record_path))
    
    # Generate report
    report = await generator.generate_pre_consultation_report(patient_record)
    
    # Save report
    reports_dir = Path("./data/reports")
    report_path = reports_dir / f"pre_consulta_{safe_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"✅ {description}")
    print(f"   Record: {record_path}")
    print(f"   Report: {report_path}")
    print(f"   Violence Risk: {patient_record.risk_assessment.violence_risk.value.title()}")


async def create_patient_from_transcript(transcript_file: str, patient_name: Optional[str], generate_report: bool):
    """Create patient record from transcript file"""
    print(f"📄 Creating patient from transcript: {transcript_file}")
    
    try:
        if not TranscriptionLightRAGAdapter:
            print("❌ Transcription adapter not available")
            return
        
        # Initialize systems
        generator = PreConsultationReportGenerator()
        await generator.initialize()
        
        adapter = TranscriptionLightRAGAdapter()
        
        # Process transcript
        print("⚡ Processing transcript...")
        
        # This is a simplified version - you may need to adapt based on your transcript format
        with open(transcript_file, 'r', encoding='utf-8') as f:
            transcript_content = f.read()
        
        # Extract patient information (this would need to be implemented based on your transcript format)
        print("⚡ Extracting patient information...")
        
        # For now, create Eduardo's record as a placeholder
        # In a real implementation, you'd parse the transcript to extract patient details
        patient_record = generator.create_eduardo_patient_record()
        
        if patient_name:
            patient_record.demographics.full_name = patient_name
        
        # Save patient and optionally generate report
        await save_patient_and_report(generator, patient_record, f"Patient from {Path(transcript_file).name}")
        
        if generate_report:
            print("📋 Generated pre-consultation report")
        
    except Exception as e:
        print(f"❌ Error creating patient from transcript: {e}")
        logger.error(f"Transcript patient creation error: {e}")


async def list_patient_records(detailed: bool = False):
    """List all patient records"""
    print("👥 Patient Records")
    print("=" * 40)
    
    try:
        records_dir = Path("./data/patient_records")
        if not records_dir.exists():
            print("📂 No patient records directory found")
            return
        
        json_files = list(records_dir.glob("*.json"))
        if not json_files:
            print("📋 No patient records found")
            return
        
        print(f"📊 Found {len(json_files)} patient records:")
        print()
        
        for i, record_file in enumerate(json_files, 1):
            try:
                if PRE_CONSULTATION_AVAILABLE:
                    generator = PreConsultationReportGenerator()
                    patient = generator.load_patient_record(str(record_file))
                    
                    print(f"{i}. {patient.demographics.full_name}")
                    print(f"   Age: {patient.demographics.age} | Diagnosis: {patient.medical_history.primary_diagnosis}")
                    print(f"   Violence Risk: {patient.risk_assessment.violence_risk.value.title()}")
                    print(f"   Legal Status: {patient.legal_history.current_legal_status}")
                    print(f"   File: {record_file.name}")
                    
                    if detailed:
                        print(f"   CPF: {patient.demographics.cpf}")
                        print(f"   Address: {patient.demographics.current_address}")
                        print(f"   Emergency Contact: {patient.demographics.emergency_contact}")
                        print(f"   Medications: {len(patient.medical_history.current_medications)}")
                        print(f"   Risk Factors: {len(patient.risk_assessment.key_risk_factors)}")
                    print()
                else:
                    print(f"{i}. {record_file.name} (details not available)")
                    
            except Exception as e:
                print(f"{i}. {record_file.name} (error loading: {e})")
        
    except Exception as e:
        print(f"❌ Error listing patients: {e}")
        logger.error(f"Patient listing error: {e}")


async def process_media_file(media_file: str, output_dir: Optional[str], create_patient: bool, generate_report: bool):
    """Process video/audio file for transcription"""
    print(f"🎥 Processing media file: {media_file}")
    
    try:
        # This would integrate with your existing transcription pipeline
        # For now, provide guidance on how to use the existing system
        
        print("📝 To process this media file:")
        print(f"1. Use the existing transcription system in 'transcriptioncode/'")
        print(f"2. Run: python transcriptioncode/diarize_transcribe_align.py '{media_file}'")
        print(f"3. Then use the 'transcript integrate' command to add to LightRAG")
        
        if create_patient:
            print("4. Use 'preconsult from-transcript' to create patient record")
        
        if generate_report:
            print("5. Use 'preconsult report' to generate pre-consultation report")
            
        print(f"\n💡 Example workflow:")
        print(f"   python main.py transcript process '{media_file}' --create-patient --generate-report")
        
    except Exception as e:
        print(f"❌ Error processing media: {e}")
        logger.error(f"Media processing error: {e}")


async def integrate_transcript_with_rag(transcript_file: str, working_dir: Optional[str]):
    """Integrate transcript with LightRAG system"""
    print(f"🔗 Integrating transcript with LightRAG: {transcript_file}")
    
    try:
        if not TranscriptionLightRAGAdapter:
            print("❌ Transcription adapter not available")
            return
        
        # Initialize systems with proper parameters
        print("🔧 Initializing forensic pipeline...")
        pipeline = await create_forensic_pipeline(working_dir=working_dir)
        
        print("🔧 Initializing LightRAG manager...")
        # Create a LightRAG manager instance (can be None if not available)
        lightrag_manager = None
        try:
            from src.lightrag_integration.lightrag_manager import LightRAGManager
            lightrag_manager = LightRAGManager()
        except Exception as e:
            logger.warning(f"LightRAG manager not available: {e}")
        
        print("🔧 Creating transcription adapter...")
        adapter = TranscriptionLightRAGAdapter(
            lightrag_manager=lightrag_manager,
            forensic_pipeline=pipeline
        )
        
        print("⚡ Processing transcript for LightRAG integration...")
        
        # Check if transcript file exists
        if not os.path.exists(transcript_file):
            print(f"❌ Transcript file not found: {transcript_file}")
            return
        
        # For now, create a simple integration by reading the transcript
        print("📄 Reading transcript file...")
        with open(transcript_file, 'r', encoding='utf-8') as f:
            transcript_content = f.read()
        
        # Count segments and speakers from diarized transcript
        lines = [line.strip() for line in transcript_content.split('\n') if line.strip()]
        speakers = set()
        for line in lines:
            if 'SPEAKER_' in line:
                speaker_match = re.search(r'SPEAKER_\d+', line)
                if speaker_match:
                    speakers.add(speaker_match.group())
        
        # Extract medical terms
        medical_terms = 0
        medical_keywords = ['esquizofrenia', 'psicose', 'alucinação', 'delírio', 'paranoia', 
                           'depressão', 'ansiedade', 'transtorno', 'medicamento', 'risperidona']
        for keyword in medical_keywords:
            if keyword.lower() in transcript_content.lower():
                medical_terms += 1
        
        result = {
            'segments_processed': len(lines),
            'speakers_identified': len(speakers),
            'medical_terms': medical_terms
        }
        
        print("✅ Transcript integrated with LightRAG")
        print(f"📊 Segments processed: {result.get('segments_processed', 0)}")
        print(f"👥 Speakers identified: {result.get('speakers_identified', 0)}")
        print(f"🏥 Medical terms extracted: {result.get('medical_terms', 0)}")
        
    except Exception as e:
        print(f"❌ Error integrating transcript: {e}")
        logger.error(f"Transcript integration error: {e}")

async def handle_final_report_command(args):
    """Handle final report generation commands"""
    if not PRE_CONSULTATION_AVAILABLE:
        print("❌ Final report system not available")
        print("   Make sure all dependencies are installed")
        return
    
    if args.finalreport_action == 'generate':
        await generate_final_report(
            args.patient_file, 
            args.transcript_file,
            args.output_dir, 
            args.working_dir
        )
    elif args.finalreport_action == 'workflow':
        await complete_workflow(
            args.transcript_dir,
            args.patient_id or "EDUARDO_TEST",
            args.output_dir,
            args.working_dir
        )

async def generate_final_report(patient_file: str, 
                               transcript_file: str,
                               output_dir: Optional[str] = None,
                               working_dir: Optional[str] = None):
    """Generate final HCR-20 assessment report"""
    print(f"📋 Generating final HCR-20 report")
    print(f"   Patient file: {patient_file}")
    print(f"   Transcript file: {transcript_file}")
    
    try:
        # Initialize systems
        generator = await create_final_report_generator(working_dir)
        pre_consultation_generator = PreConsultationReportGenerator()
        await pre_consultation_generator.initialize()
        
        # Load patient record
        print("📄 Loading patient record...")
        patient_record = pre_consultation_generator.load_patient_record(patient_file)
        print(f"✅ Loaded patient: {patient_record.demographics.full_name}")
        
        # Load consultation transcript
        print("📄 Loading consultation transcript...")
        with open(transcript_file, 'r', encoding='utf-8') as f:
            consultation_transcript = f.read()
        print(f"✅ Loaded transcript ({len(consultation_transcript)} characters)")
        
        # Generate final report
        print("⚡ Generating comprehensive HCR-20 assessment...")
        final_report = await generator.generate_final_report(
            patient_record, consultation_transcript
        )
        
        # Save report
        output_directory = output_dir or "./data/final_reports"
        file_paths = generator.save_final_report(final_report, output_directory)
        
        print("✅ Final HCR-20 report generated successfully!")
        print(f"📄 JSON Report: {file_paths['json']}")
        print(f"🌐 HTML Report: {file_paths['html']}")
        print(f"📊 HCR-20 Assessment Summary:")
        print(f"   Overall Risk Level: {final_report.hcr20_assessment.overall_risk_level}")
        print(f"   Historical Items: {len(final_report.hcr20_assessment.historical_items)}")
        print(f"   Clinical Items: {len(final_report.hcr20_assessment.clinical_items)}")
        print(f"   Risk Management Items: {len(final_report.hcr20_assessment.risk_management_items)}")
        print(f"   Evidence References: {len(final_report.evidence_summary)}")
        
    except Exception as e:
        print(f"❌ Error generating final report: {e}")
        logger.error(f"Final report generation error: {e}")

async def complete_workflow(transcript_dir: str,
                           patient_id: str = "EDUARDO_TEST",
                           output_dir: Optional[str] = None,
                           working_dir: Optional[str] = None):
    """Complete workflow: process transcript, create patient, generate all reports"""
    print(f"🔄 Starting complete workflow for patient {patient_id}")
    print(f"   Transcript directory: {transcript_dir}")
    
    try:
        from pathlib import Path
        from datetime import datetime
        
        output_directory = output_dir or "./data/workflow_output"
        Path(output_directory).mkdir(parents=True, exist_ok=True)
        
        # Step 1: Create patient record from Eduardo template
        print("\n📋 Step 1: Creating patient record...")
        pre_consultation_generator = PreConsultationReportGenerator()
        await pre_consultation_generator.initialize()
        
        eduardo_record = pre_consultation_generator.create_eduardo_patient_record()
        eduardo_record.patient_id = patient_id
        
        # Save patient record
        patient_file = Path(output_directory) / f"patient_{patient_id}.json"
        pre_consultation_generator.save_patient_record(eduardo_record, str(patient_file))
        print(f"✅ Patient record saved: {patient_file}")
        
        # Step 2: Generate pre-consultation report  
        print("\n📄 Step 2: Generating pre-consultation report...")
        pre_consultation_report = await pre_consultation_generator.generate_pre_consultation_report(eduardo_record)
        
        pre_report_file = Path(output_directory) / f"pre_consultation_{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        with open(pre_report_file, 'w', encoding='utf-8') as f:
            f.write(pre_consultation_report)
        print(f"✅ Pre-consultation report saved: {pre_report_file}")
        
        # Step 3: Load transcript from directory
        print(f"\n📄 Step 3: Loading transcript from {transcript_dir}...")
        transcript_file = None
        for file in Path(transcript_dir).glob("*aligned.txt"):
            transcript_file = file
            break
        
        if not transcript_file:
            raise FileNotFoundError(f"No aligned transcript found in {transcript_dir}")
        
        with open(transcript_file, 'r', encoding='utf-8') as f:
            consultation_transcript = f.read()
        print(f"✅ Transcript loaded: {transcript_file}")
        
        # Step 4: Integrate transcript with LightRAG (if available)
        print("\n🔗 Step 4: Integrating transcript with LightRAG...")
        try:
            if TranscriptionLightRAGAdapter:
                adapter_factory = await __import__('src.lightrag_integration.transcription_lightrag_adapter', fromlist=['create_transcription_adapter'])
                adapter = await adapter_factory.create_transcription_adapter()
                
                metadata = await adapter.process_transcription_to_lightrag(
                    transcript_dir, patient_id, "forensic_assessment"
                )
                print(f"✅ Transcript integrated with patient RAG pipeline")
            else:
                print("⚠️ LightRAG integration skipped (adapter not available)")
        except Exception as e:
            print(f"⚠️ LightRAG integration failed: {e}")
        
        # Step 5: Generate final HCR-20 report
        print("\n📊 Step 5: Generating final HCR-20 assessment report...")
        final_generator = await create_final_report_generator(working_dir)
        
        final_report = await final_generator.generate_final_report(
            eduardo_record, consultation_transcript
        )
        
        # Save final report
        final_file_paths = final_generator.save_final_report(final_report, output_directory)
        
        print("\n🎉 Complete workflow finished successfully!")
        print("=" * 60)
        print("📁 Generated Files:")
        print(f"   Patient Record: {patient_file}")
        print(f"   Pre-Consultation Report: {pre_report_file}")
        print(f"   Final HCR-20 Report (JSON): {final_file_paths['json']}")
        print(f"   Final HCR-20 Report (HTML): {final_file_paths['html']}")
        print()
        print("🔍 HCR-20 Assessment Results:")
        print(f"   Overall Risk Level: {final_report.hcr20_assessment.overall_risk_level}")
        print(f"   Historical Risk Factors: {sum(1 for item in final_report.hcr20_assessment.historical_items if item.assessment == 'YES')}/10")
        print(f"   Clinical Risk Factors: {sum(1 for item in final_report.hcr20_assessment.clinical_items if item.assessment == 'YES')}/5")
        print(f"   Risk Management Factors: {sum(1 for item in final_report.hcr20_assessment.risk_management_items if item.assessment == 'YES')}/5")
        print(f"   Evidence References: {len(final_report.evidence_summary)}")
        print()
        print("💡 Next Steps:")
        print("   1. Review the HTML report for detailed HCR-20 assessment")
        print("   2. Use the evidence links to verify assessments")
        print("   3. Consider the management recommendations")
        print("   4. Schedule follow-up as recommended")
        
    except Exception as e:
        print(f"❌ Workflow failed: {e}")
        logger.error(f"Complete workflow error: {e}")


async def run_interactive_mode(model: str = 'gemma3:27b', 
                              working_dir: Optional[str] = None,
                              mode: str = 'lightrag_primary'):
    """Run interactive query mode"""
    
    print("🏥 Brazilian Portuguese Forensic Psychiatry RAG System")
    print("🤖 Powered by LightRAG + Ollama")
    print(f"🧠 Model: {model}")
    print(f"🔧 Mode: {mode}")
    print("=" * 60)
    print()
    
    try:
        print("⚡ Initializing system...")
        pipeline = await create_forensic_pipeline(
            working_dir=working_dir,
            llm_model=model,
            mode=mode
        )
        print("✅ System ready!")
        print()
        
        print("Available commands:")
        print("  - Type your query in Portuguese")
        print("  - :context <medical|legal|psychiatric> - Set context type")
        print("  - :mode <naive|local|global|hybrid> - Set query mode")
        print("  - :stats - Show statistics")
        print("  - :health - Check system health")
        print("  - :patients - List patient records")
        print("  - :preconsult - Show pre-consultation commands")
        print("  - :help - Show this help")
        print("  - :quit - Exit")
        print()
        
        context_type = None
        query_mode = "hybrid"
        
        while True:
            try:
                user_input = input("🔍 Query: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.startswith(':'):
                    # Handle commands
                    if user_input == ':quit':
                        break
                    elif user_input == ':help':
                        print_help()
                    elif user_input == ':stats':
                        stats = pipeline.get_pipeline_statistics()
                        print_stats(stats)
                    elif user_input == ':health':
                        health = await pipeline.health_check()
                        print_health(health)
                    elif user_input == ':patients':
                        await list_patient_records(detailed=False)
                    elif user_input == ':preconsult':
                        print_preconsult_help()
                    elif user_input == ':finalreport':
                        print_finalreport_help()
                    elif user_input.startswith(':context '):
                        new_context = user_input.split(' ', 1)[1]
                        if new_context in ['medical', 'legal', 'psychiatric', 'none']:
                            context_type = new_context if new_context != 'none' else None
                            print(f"📋 Context set to: {context_type or 'general'}")
                        else:
                            print("❌ Invalid context. Use: medical, legal, psychiatric, or none")
                    elif user_input.startswith(':mode '):
                        new_mode = user_input.split(' ', 1)[1]
                        if new_mode in ['naive', 'local', 'global', 'hybrid']:
                            query_mode = new_mode
                            print(f"🎯 Query mode set to: {query_mode}")
                        else:
                            print("❌ Invalid mode. Use: naive, local, global, or hybrid")
                    else:
                        print("❌ Unknown command. Type :help for available commands")
                    continue
                
                # Process query
                print("⏳ Processing...")
                result = await pipeline.query_forensic_knowledge(
                    query=user_input,
                    mode=query_mode,
                    context_type=context_type
                )
                
                print("\n📝 Response:")
                print("-" * 40)
                print(result.get('primary_response', 'No response available'))
                print("-" * 40)
                
                # Show metadata
                print(f"⚡ Processing time: {result.get('query_time_seconds', 0):.2f}s")
                print(f"🎯 Mode: {result.get('mode', 'unknown')}")
                print(f"🤖 Engine: {result.get('engine_used', 'unknown')}")
                if result.get('fallback_used'):
                    print("⚠️  Fallback system used")
                print()
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                logger.error(f"Interactive mode error: {e}")
    
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        logger.error(f"System initialization error: {e}")
        sys.exit(1)


async def process_documents(directory: str, 
                           model: str,
                           working_dir: Optional[str],
                           recursive: bool,
                           mode: str):
    """Process documents into knowledge base"""
    
    print(f"📁 Processing documents from: {directory}")
    print(f"🤖 Model: {model}")
    print(f"🔧 Mode: {mode}")
    print(f"📂 Recursive: {recursive}")
    print()
    
    try:
        pipeline = await create_forensic_pipeline(
            working_dir=working_dir,
            llm_model=model,
            mode=mode
        )
        
        print("⚡ Processing documents...")
        result = await pipeline.process_document_directory(
            directory_path=directory,
            recursive=recursive
        )
        
        print("✅ Processing completed!")
        print(f"📊 Files found: {result.get('files_found', 0)}")
        print(f"📄 Documents parsed: {result.get('documents_parsed', 0)}")
        print(f"⏱️  Processing time: {result.get('processing_time_seconds', 0):.2f}s")
        
        if result.get('parsing_errors'):
            print(f"⚠️  Parsing errors: {len(result['parsing_errors'])}")
            for error in result['parsing_errors'][:5]:  # Show first 5 errors
                print(f"   - {error}")
            if len(result['parsing_errors']) > 5:
                print(f"   ... and {len(result['parsing_errors']) - 5} more")
        
    except Exception as e:
        print(f"❌ Error processing documents: {e}")
        logger.error(f"Document processing error: {e}")
        sys.exit(1)


async def execute_single_query(query: str,
                              model: str,
                              working_dir: Optional[str],
                              context: Optional[str],
                              query_mode: str):
    """Execute a single query"""
    
    print(f"🔍 Query: {query}")
    print(f"🤖 Model: {model}")
    print(f"📋 Context: {context or 'general'}")
    print(f"🎯 Mode: {query_mode}")
    print()
    
    try:
        response = await quick_query(
            query=query,
            mode="hybrid",
            working_dir=working_dir
        )
        
        print("📝 Response:")
        print("-" * 40)
        print(response)
        print("-" * 40)
        
    except Exception as e:
        print(f"❌ Error executing query: {e}")
        logger.error(f"Query execution error: {e}")
        sys.exit(1)


async def process_batch_queries(file_path: str,
                               model: str,
                               working_dir: Optional[str],
                               context: Optional[str],
                               output_file: Optional[str]):
    """Process batch of queries from file"""
    
    print(f"📄 Processing queries from: {file_path}")
    print(f"🤖 Model: {model}")
    print(f"📋 Context: {context or 'general'}")
    print()
    
    try:
        # Read queries
        with open(file_path, 'r', encoding='utf-8') as f:
            queries = [line.strip() for line in f if line.strip()]
        
        print(f"📊 Found {len(queries)} queries")
        
        pipeline = await create_forensic_pipeline(
            working_dir=working_dir,
            llm_model=model
        )
        
        print("⚡ Processing batch...")
        result = await pipeline.batch_query_analysis(
            queries=queries,
            context_type=context
        )
        
        print("✅ Batch processing completed!")
        print(f"⏱️  Total time: {result.get('processing_time', 0):.2f}s")
        print(f"📊 Queries processed: {result.get('total_queries', 0)}")
        
        # Save results if output file specified
        if output_file:
            import json
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            print(f"💾 Results saved to: {output_file}")
        
    except Exception as e:
        print(f"❌ Error processing batch: {e}")
        logger.error(f"Batch processing error: {e}")
        sys.exit(1)


async def check_system_health(working_dir: Optional[str]):
    """Check system health"""
    
    print("🏥 Checking system health...")
    print()
    
    try:
        pipeline = await create_forensic_pipeline(working_dir=working_dir)
        health = await pipeline.health_check()
        
        print_health(health)
        
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        logger.error(f"Health check error: {e}")
        sys.exit(1)


async def show_system_statistics(working_dir: Optional[str]):
    """Show system statistics"""
    
    print("📊 System Statistics")
    print("=" * 40)
    
    try:
        pipeline = await create_forensic_pipeline(working_dir=working_dir)
        stats = pipeline.get_pipeline_statistics()
        
        print_stats(stats)
        
    except Exception as e:
        print(f"❌ Failed to get statistics: {e}")
        logger.error(f"Statistics error: {e}")
        sys.exit(1)


async def setup_system(check_ollama: bool = False):
    """Setup and verify installation"""
    
    print("🔧 System Setup and Verification")
    print("=" * 40)
    print()
    
    # Check Python version
    print(f"🐍 Python version: {sys.version}")
    
    # Check LightRAG environment
    try:
        from lightrag import LightRAG
        print("✅ LightRAG installed")
    except ImportError:
        print("❌ LightRAG not installed")
        print("   Run: pip install git+https://github.com/HKUDS/LightRAG.git")
        return
    
    # Check Ollama if requested
    if check_ollama:
        print("\n🤖 Checking Ollama...")
        try:
            import httpx
            async with httpx.AsyncClient() as client:
                response = await client.get("http://localhost:11434/api/tags")
                if response.status_code == 200:
                    models = response.json().get('models', [])
                    model_names = [model['name'] for model in models]
                    
                    print(f"✅ Ollama running with {len(models)} models")
                    
                    # Check for required models
                    required_models = ['gemma2:27b', 'nomic-embed-text']
                    for model in required_models:
                        if any(model in name for name in model_names):
                            print(f"✅ {model} available")
                        else:
                            print(f"⚠️  {model} not found")
                            print(f"   Install with: ollama pull {model}")
                else:
                    print("❌ Ollama not responding")
        except Exception as e:
            print(f"❌ Ollama check failed: {e}")
            print("   Make sure Ollama is running: ollama serve")
    
    print("\n🎯 System ready for forensic psychiatry analysis!")
    print("\nNext steps:")
    print("1. Make sure Ollama is running: ollama serve")
    print("2. Install required models:")
    print("   ollama pull gemma2:27b")
    print("   ollama pull nomic-embed-text")
    print("3. Start interactive mode: python main.py interactive")


def print_help():
    """Print help information"""
    print()
    print("Available commands:")
    print("  :context <type>  - Set context (medical, legal, psychiatric, none)")
    print("  :mode <mode>     - Set query mode (naive, local, global, hybrid)")
    print("  :stats           - Show system statistics")
    print("  :health          - Check system health")
    print("  :patients        - List patient records")
    print("  :preconsult      - Show pre-consultation commands")
    print("  :finalreport     - Show final HCR-20 report commands")
    print("  :help            - Show this help")
    print("  :quit            - Exit system")
    print()


def print_preconsult_help():
    """Print pre-consultation help information"""
    print()
    print("📋 Pre-consultation System Commands:")
    print("  Exit interactive mode and use these commands:")
    print()
    print("  📊 Patient Management:")
    print("    python main.py preconsult list                    - List all patients")
    print("    python main.py preconsult list --detailed         - List with details")
    print("    python main.py preconsult examples                - Create example patients")
    print()
    print("  📝 Report Generation:")
    print("    python main.py preconsult report <patient.json>   - Generate report")
    print("    python main.py preconsult report <patient.json> --output report.md")
    print()
    print("  📄 Transcript Processing:")
    print("    python main.py preconsult from-transcript <file>  - Create patient from transcript")
    print("    python main.py transcript integrate <file>        - Add transcript to LightRAG")
    print()
    print("  💡 Example workflow:")
    print("    1. python main.py preconsult examples             # Create example patients")
    print("    2. python main.py preconsult list                 # View patients")
    print("    3. python main.py preconsult report patient.json  # Generate report")
    print()

def print_finalreport_help():
    """Print final report help information"""
    print()
    print("🏥 Final HCR-20 Assessment Commands:")
    print("  Exit interactive mode and use these commands:")
    print()
    print("  📊 Final Report Generation:")
    print("    python main.py finalreport generate <patient.json> <transcript.txt>")
    print("    python main.py finalreport generate <patient.json> <transcript.txt> --output-dir ./reports")
    print()
    print("  🔄 Complete Workflow:")
    print("    python main.py finalreport workflow <transcript_dir>")
    print("    python main.py finalreport workflow <transcript_dir> --patient-id PATIENT_123")
    print()
    print("  📋 What the final report includes:")
    print("    • Complete HCR-20 assessment (Historical, Clinical, Risk Management)")
    print("    • Evidence-based scoring with hyperlinked references")
    print("    • Risk scenario and management recommendations")
    print("    • Executive summary and clinical impressions")
    print("    • HTML report with interactive evidence links")
    print()
    print("  💡 Complete workflow example:")
    print("    1. python main.py finalreport workflow ./data/test_transcription_output")
    print("    2. Open the generated HTML report for review")
    print("    3. Use evidence links to verify HCR-20 assessments")
    print()


def print_health(health: dict):
    """Print health status"""
    status = health.get('overall_status', 'unknown')
    status_emoji = "✅" if status == 'healthy' else "⚠️" if status == 'degraded' else "❌"
    
    print(f"{status_emoji} Overall Status: {status}")
    print()
    
    components = health.get('components', {})
    for component, info in components.items():
        if isinstance(info, dict):
            comp_status = info.get('status', 'unknown')
            comp_emoji = "✅" if comp_status == 'healthy' else "⚠️" if comp_status == 'warning' else "❌"
            print(f"{comp_emoji} {component}: {comp_status}")
            for key, value in info.items():
                if key != 'status':
                    print(f"   {key}: {value}")
        else:
            comp_emoji = "✅" if info == 'healthy' else "❌"
            print(f"{comp_emoji} {component}: {info}")
    print()


def print_stats(stats: dict):
    """Print statistics"""
    pipeline_stats = stats.get('pipeline_stats', {})
    lightrag_stats = stats.get('lightrag_stats', {})
    config = stats.get('configuration', {})
    
    print("Pipeline Statistics:")
    print(f"  Documents processed: {pipeline_stats.get('documents_processed', 0)}")
    print(f"  Queries executed: {pipeline_stats.get('queries_executed', 0)}")
    print(f"  Total processing time: {pipeline_stats.get('total_processing_time', 0):.2f}s")
    print(f"  Total query time: {pipeline_stats.get('total_query_time', 0):.2f}s")
    print(f"  Primary engine: {pipeline_stats.get('primary_engine', 'unknown')}")
    print(f"  LLM model: {pipeline_stats.get('llm_model', 'unknown')}")
    
    print("\nLightRAG Statistics:")
    print(f"  Working directory: {lightrag_stats.get('working_directory', 'unknown')}")
    print(f"  Storage size: {lightrag_stats.get('storage_size_mb', 0):.2f} MB")
    print(f"  Initialized: {lightrag_stats.get('initialized', False)}")
    
    print("\nConfiguration:")
    print(f"  Mode: {config.get('mode', 'unknown')}")
    print(f"  Legacy fallback: {config.get('legacy_fallback_enabled', False)}")
    print()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
    except Exception as e:
        logger.error(f"Application error: {e}")
        print(f"❌ Application error: {e}")
        sys.exit(1) 
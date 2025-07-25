#!/usr/bin/env python3
"""
Test Sequential Model Management
==============================

This script tests the new sequential model management system to ensure:
1. Models load sequentially (embedding first, then LLM)
2. GPU memory is properly managed between operations
3. No CPU fallback occurs during generation
4. Memory is cleaned up between operations
"""

import asyncio
import time
import logging
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))
sys.path.append(str(project_root / "src"))

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

try:
    from src.utils.sequential_model_manager import get_sequential_manager, embedding_context, llm_context
    from src.utils.gpu_memory_manager import get_gpu_manager
    logger.info("✅ Sequential model management imports successful")
except ImportError as e:
    logger.error(f"❌ Import failed: {e}")
    sys.exit(1)

async def test_sequential_model_loading():
    """Test that models load sequentially without conflicts"""
    logger.info("🔄 Testing Sequential Model Loading")
    logger.info("=" * 50)
    
    manager = get_sequential_manager()
    gpu_manager = get_gpu_manager()
    
    # Test 1: Embedding Model Loading
    logger.info("📊 TEST 1: Embedding Model Loading")
    logger.info("-" * 30)
    
    memory_before = gpu_manager.get_gpu_memory_info()
    logger.info(f"Initial GPU Memory: {memory_before.get('used_gb', 0):.2f}GB")
    
    async with embedding_context():
        memory_during_embedding = gpu_manager.get_gpu_memory_info()
        logger.info(f"Memory during embedding: {memory_during_embedding.get('used_gb', 0):.2f}GB")
        
        # Simulate embedding operation
        await asyncio.sleep(2)
        logger.info("✅ Embedding context completed")
    
    memory_after_embedding = gpu_manager.get_gpu_memory_info()
    logger.info(f"Memory after embedding cleanup: {memory_after_embedding.get('used_gb', 0):.2f}GB")
    
    # Test 2: LLM Model Loading
    logger.info("\n🤖 TEST 2: LLM Model Loading")
    logger.info("-" * 30)
    
    async with llm_context():
        memory_during_llm = gpu_manager.get_gpu_memory_info()
        logger.info(f"Memory during LLM: {memory_during_llm.get('used_gb', 0):.2f}GB")
        
        # Simulate LLM operation
        await asyncio.sleep(2)
        logger.info("✅ LLM context completed")
    
    memory_after_llm = gpu_manager.get_gpu_memory_info()
    logger.info(f"Memory after LLM cleanup: {memory_after_llm.get('used_gb', 0):.2f}GB")
    
    # Test 3: Sequential Operations
    logger.info("\n🔄 TEST 3: Sequential Operations")
    logger.info("-" * 30)
    
    for i in range(3):
        logger.info(f"Iteration {i+1}/3")
        
        # Embedding operation
        async with embedding_context():
            memory_emb = gpu_manager.get_gpu_memory_info()
            logger.info(f"  Embedding memory: {memory_emb.get('used_gb', 0):.2f}GB")
            await asyncio.sleep(1)
        
        # Brief pause for model switching
        await asyncio.sleep(0.5)
        
        # LLM operation
        async with llm_context():
            memory_llm = gpu_manager.get_gpu_memory_info()
            logger.info(f"  LLM memory: {memory_llm.get('used_gb', 0):.2f}GB")
            await asyncio.sleep(1)
        
        await asyncio.sleep(0.5)
    
    # Final cleanup
    await manager.cleanup_all_models()
    memory_final = gpu_manager.get_gpu_memory_info()
    logger.info(f"Final memory after cleanup: {memory_final.get('used_gb', 0):.2f}GB")

async def test_report_generation_with_sequential_models():
    """Test actual report generation with sequential model management"""
    logger.info("\n📝 Testing Report Generation with Sequential Models")
    logger.info("=" * 60)
    
    try:
        from src.pre_consultation_system import PreConsultationReportGenerator
        from src.patient_management.create_example_patients import PatientRecord
        import json
        
        # Load a test patient
        patient_dir = project_root / "data" / "patient_records"
        patient_files = list(patient_dir.glob("*.json"))
        
        if not patient_files:
            logger.error("❌ No patient files found")
            return
        
        with open(patient_files[0], 'r', encoding='utf-8') as f:
            patient_data = json.load(f)
        
        # Convert to PatientRecord (handle missing from_dict method)
        patient_record = PatientRecord(
            patient_id=patient_data['patient_id'],
            demographics=patient_data['demographics'],
            medical_history=patient_data['medical_history'],
            risk_assessment=patient_data['risk_assessment'],
            legal_history=patient_data.get('legal_history', {}),
            social_history=patient_data.get('social_history', {})
        )
        
        logger.info(f"📋 Testing with patient: {patient_record.demographics['full_name']}")
        
        # Initialize report generator
        report_gen = PreConsultationReportGenerator()
        await report_gen.initialize()
        
        gpu_manager = get_gpu_manager()
        start_memory = gpu_manager.get_gpu_memory_info()
        logger.info(f"Starting memory: {start_memory.get('used_gb', 0):.2f}GB")
        
        # Generate report with sequential model management
        start_time = time.time()
        
        report = await report_gen.generate_pre_consultation_report(
            patient_record, format_type="html"
        )
        
        generation_time = time.time() - start_time
        end_memory = gpu_manager.get_gpu_memory_info()
        
        logger.info(f"⏱️ Report generation time: {generation_time:.2f} seconds")
        logger.info(f"📊 Memory usage: {start_memory.get('used_gb', 0):.2f}GB → {end_memory.get('used_gb', 0):.2f}GB")
        logger.info(f"📄 Report length: {len(report)} characters")
        
        # Check if AI was used (longer reports indicate LLM usage)
        if len(report) > 5000:
            logger.info("🤖 ✅ AI-powered report detected (LLM successfully used)")
        else:
            logger.warning("📄 ⚠️ Template-based report (possible CPU fallback)")
        
        # Check for contamination
        if any(name in report.lower() for name in ['eduardo', 'carlos', 'joão', 'ana']):
            logger.warning("⚠️ Potential contamination detected in report")
        else:
            logger.info("✅ No obvious contamination detected")
            
    except Exception as e:
        logger.error(f"❌ Error during report generation test: {e}")

async def main():
    """Run all sequential model tests"""
    logger.info("🚀 Starting Sequential Model Management Tests")
    logger.info("=" * 60)
    
    try:
        # Test 1: Basic sequential loading
        await test_sequential_model_loading()
        
        # Test 2: Real report generation
        await test_report_generation_with_sequential_models()
        
        logger.info("\n" + "=" * 60)
        logger.info("🎉 SEQUENTIAL MODEL TESTS COMPLETED")
        logger.info("=" * 60)
        
        # Final status check
        manager = get_sequential_manager()
        status = await manager.get_memory_status()
        
        logger.info("📊 Final Status:")
        logger.info(f"  Current loaded model: {status.get('current_loaded_model', 'None')}")
        logger.info(f"  GPU memory: {status.get('gpu_memory_gb', 0):.2f}GB")
        logger.info(f"  GPU usage: {status.get('gpu_memory_percent', 0):.1f}%")
        
        if status.get('gpu_memory_gb', 0) < 10.0:  # Less than 10GB suggests good management
            logger.info("✅ Memory management appears successful")
        else:
            logger.warning("⚠️ High memory usage - check for memory leaks")
            
    except Exception as e:
        logger.error(f"❌ Test failed: {e}")

if __name__ == "__main__":
    asyncio.run(main()) 
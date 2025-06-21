#!/usr/bin/env python3
"""
Test script for the integrated Brazilian Portuguese Forensic Psychiatry RAG System
Tests LightRAG + Ollama integration with all components connected
"""

import asyncio
import sys
from pathlib import Path
from loguru import logger
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.lightrag_integration.forensic_rag_pipeline import create_forensic_pipeline, quick_forensic_query
from src.processing_pipeline import create_lightrag_pipeline, process_document_with_lightrag


async def test_system_health():
    """Test system health and connectivity"""
    print("🏥 TESTING SYSTEM HEALTH")
    print("=" * 50)
    
    try:
        # Test pipeline creation
        pipeline = await create_forensic_pipeline(
            llm_model="gemma2:27b",
            mode="lightrag_primary"
        )
        
        # Run health check
        health = await pipeline.health_check()
        
        print(f"Overall Status: {health.get('overall_status', 'unknown')}")
        print("\nComponent Status:")
        for component, info in health.get('components', {}).items():
            if isinstance(info, dict):
                status = info.get('status', 'unknown')
                print(f"  ✅ {component}: {status}")
                for key, value in info.items():
                    if key != 'status':
                        print(f"     {key}: {value}")
            else:
                print(f"  ✅ {component}: {info}")
        
        return health.get('overall_status') == 'healthy'
        
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False


async def test_ollama_connectivity():
    """Test Ollama connectivity and model availability"""
    print("\n🤖 TESTING OLLAMA CONNECTIVITY")
    print("=" * 50)
    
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
                all_available = True
                
                for model in required_models:
                    found = any(model in name for name in model_names)
                    if found:
                        print(f"✅ {model} available")
                    else:
                        print(f"❌ {model} not found")
                        print(f"   Install with: ollama pull {model}")
                        all_available = False
                
                return all_available
            else:
                print(f"❌ Ollama not responding: {response.status_code}")
                return False
                
    except Exception as e:
        print(f"❌ Ollama connectivity test failed: {e}")
        print("   Make sure Ollama is running: ollama serve")
        return False


async def test_lightrag_integration():
    """Test LightRAG integration"""
    print("\n🔬 TESTING LIGHTRAG INTEGRATION")
    print("=" * 50)
    
    try:
        # Test LightRAG manager creation
        from src.lightrag_integration.lightrag_manager import create_lightrag_manager
        
        manager = create_lightrag_manager(
            working_dir="./test_data/lightrag",
            llm_model="gemma2:27b"
        )
        
        # Initialize
        await manager.initialize_async()
        print("✅ LightRAG manager initialized")
        
        # Test simple query
        test_query = "Sistema de teste funcionando?"
        result = await manager.query_async(test_query, mode="naive")
        
        if 'result' in result:
            print("✅ LightRAG query successful")
            print(f"   Query: {test_query}")
            print(f"   Response length: {len(result['result'])} characters")
        else:
            print("⚠️  LightRAG query returned no result")
            print(f"   Response: {result}")
            
        # Get statistics
        stats = manager.get_graph_statistics()
        print(f"✅ Graph statistics retrieved")
        print(f"   Working directory: {stats.get('working_directory')}")
        print(f"   Storage size: {stats.get('storage_size_mb', 0):.2f} MB")
        
        return True
        
    except Exception as e:
        print(f"❌ LightRAG integration test failed: {e}")
        return False


async def test_forensic_pipeline():
    """Test forensic RAG pipeline"""
    print("\n🧠 TESTING FORENSIC RAG PIPELINE")
    print("=" * 50)
    
    try:
        # Create pipeline
        pipeline = await create_forensic_pipeline(
            llm_model="gemma2:27b",
            mode="lightrag_primary"
        )
        print("✅ Forensic pipeline created")
        
        # Test query with context
        test_queries = [
            ("Quais são os critérios para avaliação de imputabilidade?", "legal"),
            ("Como avaliar transtornos de personalidade?", "medical"),
            ("Procedimentos para perícia psiquiátrica", "psychiatric")
        ]
        
        for query, context in test_queries:
            print(f"\n   Testing query with {context} context:")
            print(f"   Query: {query}")
            
            result = await pipeline.query_forensic_knowledge(
                query=query,
                context_type=context,
                mode="hybrid"
            )
            
            if result.get('success'):
                response_length = len(result.get('primary_response', ''))
                print(f"   ✅ Response: {response_length} characters")
                print(f"   ⚡ Time: {result.get('query_time_seconds', 0):.2f}s")
                print(f"   🤖 Engine: {result.get('engine_used', 'unknown')}")
            else:
                print(f"   ❌ Query failed: {result.get('error', 'Unknown error')}")
        
        return True
        
    except Exception as e:
        print(f"❌ Forensic pipeline test failed: {e}")
        return False


async def test_document_processing():
    """Test document processing"""
    print("\n📄 TESTING DOCUMENT PROCESSING")
    print("=" * 50)
    
    try:
        # Create a test document
        test_doc_path = Path("test_document.txt")
        test_content = """
        RELATÓRIO PSIQUIÁTRICO FORENSE
        
        Paciente: João Silva
        Data: 15/03/2024
        
        O paciente foi submetido a avaliação psiquiátrica para determinação de capacidade criminal.
        
        HISTÓRICO:
        - Diagnóstico prévio de esquizofrenia paranoide
        - Uso de medicação antipsicótica
        - Episódios psicóticos anteriores
        
        AVALIAÇÃO ATUAL:
        - Paciente apresenta delírios persecutórios
        - Alucinações auditivas presentes
        - Insight prejudicado sobre sua condição
        
        CONCLUSÃO:
        Paciente apresenta transtorno mental que compromete sua capacidade de entendimento 
        sobre a ilicitude do ato praticado.
        
        Dr. Maria Santos
        CRM 12345
        """
        
        # Write test document
        with open(test_doc_path, 'w', encoding='utf-8') as f:
            f.write(test_content)
        
        print(f"✅ Test document created: {test_doc_path}")
        
        # Process with LightRAG pipeline
        pipeline = create_lightrag_pipeline(llm_model="gemma2:27b")
        
        result = await pipeline.process_single_document(
            str(test_doc_path), 
            model_type="lightrag"
        )
        
        if 'error' not in result:
            print("✅ Document processed successfully")
            print(f"   Document ID: {result['document']['id']}")
            print(f"   Content length: {result['document']['content_length']}")
            print(f"   Processing time: {result['processing_info']['processing_time']:.2f}s")
            
            if 'lightrag_processing' in result:
                lightrag_result = result['lightrag_processing']
                print(f"   LightRAG insertions: {lightrag_result.get('successful_insertions', 0)}")
        else:
            print(f"❌ Document processing failed: {result.get('error')}")
            return False
        
        # Clean up
        test_doc_path.unlink()
        print("✅ Test document cleaned up")
        
        return True
        
    except Exception as e:
        print(f"❌ Document processing test failed: {e}")
        # Clean up on error
        if test_doc_path.exists():
            test_doc_path.unlink()
        return False


async def test_quick_query():
    """Test quick query function"""
    print("\n⚡ TESTING QUICK QUERY FUNCTION")
    print("=" * 50)
    
    try:
        query = "O que caracteriza um transtorno psicótico?"
        print(f"Query: {query}")
        
        start_time = time.time()
        response = await quick_forensic_query(
            query=query,
            context_type="medical",
            llm_model="gemma2:27b"
        )
        end_time = time.time()
        
        print(f"✅ Quick query successful")
        print(f"   Response length: {len(response)} characters")
        print(f"   Time: {end_time - start_time:.2f}s")
        print(f"   First 100 chars: {response[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Quick query test failed: {e}")
        return False


async def run_integration_tests():
    """Run all integration tests"""
    print("🧪 BRAZILIAN PORTUGUESE FORENSIC PSYCHIATRY RAG SYSTEM")
    print("🤖 LightRAG + Ollama Integration Tests")
    print("=" * 70)
    
    tests = [
        ("System Health", test_system_health),
        ("Ollama Connectivity", test_ollama_connectivity),
        ("LightRAG Integration", test_lightrag_integration),
        ("Forensic Pipeline", test_forensic_pipeline),
        ("Document Processing", test_document_processing),
        ("Quick Query", test_quick_query)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n🔬 Running {test_name} test...")
        try:
            success = await test_func()
            results[test_name] = success
            if success:
                print(f"✅ {test_name} test PASSED")
            else:
                print(f"❌ {test_name} test FAILED")
        except Exception as e:
            print(f"❌ {test_name} test ERROR: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "=" * 70)
    print("📊 TEST SUMMARY")
    print("=" * 70)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, success in results.items():
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"  {status} {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED! System is ready for production use.")
        print("\nNext steps:")
        print("1. Start the system: python main.py interactive")
        print("2. Process documents: python main.py process /path/to/documents")
        print("3. Query knowledge: python main.py query 'Your query here'")
    else:
        print("⚠️  Some tests failed. Please check the configuration and dependencies.")
        print("\nTroubleshooting:")
        print("1. Make sure Ollama is running: ollama serve")
        print("2. Install required models:")
        print("   ollama pull gemma2:27b")
        print("   ollama pull nomic-embed-text")
        print("3. Check LightRAG installation in lightrag_env")
    
    return passed == total


if __name__ == "__main__":
    try:
        success = asyncio.run(run_integration_tests())
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n👋 Tests interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Test suite failed: {e}")
        logger.error(f"Integration test error: {e}")
        sys.exit(1) 
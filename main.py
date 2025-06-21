#!/usr/bin/env python3
"""
Main entry point for the Brazilian Portuguese Forensic Psychiatry RAG System
Uses LightRAG with Ollama (Gemma3:27B) for completely local operation
"""

import asyncio
import argparse
import sys
from pathlib import Path
from typing import Optional, List
from loguru import logger

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.lightrag_integration.forensic_rag_pipeline import (
    create_forensic_pipeline, 
    quick_forensic_query,
    ForensicRAGPipeline
)
from src.utils.config import load_config
from src.utils.gpu_memory_manager import GPUMemoryManager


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
        response = await quick_forensic_query(
            query=query,
            working_dir=working_dir,
            context_type=context,
            llm_model=model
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
    print("  :help            - Show this help")
    print("  :quit            - Exit system")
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
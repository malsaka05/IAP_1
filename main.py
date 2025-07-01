#!/usr/bin/env python3
"""
V2RT 0.2 - Brazilian Portuguese Forensic Psychiatry RAG System
Main Entry Point - Organized Codebase

This is the main entry point that delegates to the core system in src/core/main.py
All essential components are now organized in the src/ directory:
- src/core/ - Core system functionality
- src/transcription/ - Video/audio transcription and diarization 
- src/patient_management/ - Patient data creation and management
- src/lightrag_integration/ - LightRAG integration modules
- src/utils/ - Utility functions and helpers
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Import and run the main system  
from core.main import main

if __name__ == "__main__":
    import asyncio
    asyncio.run(main()) 
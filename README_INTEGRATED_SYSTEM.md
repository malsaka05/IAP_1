# Brazilian Portuguese Forensic Psychiatry RAG System
## LightRAG + Ollama Integration

🏥 **Complete local forensic psychiatry RAG system using LightRAG with Ollama (Gemma3:27B)**

## Overview

This system provides advanced RAG capabilities for Brazilian Portuguese medical and legal documents in forensic psychiatry, using:

- **LightRAG**: Graph-based RAG with entity and relationship extraction
- **Ollama**: Local LLM inference with Gemma3:27B
- **Portuguese Optimization**: Specialized for Brazilian medical/legal terminology
- **Completely Local**: No external API calls or online dependencies

## System Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Documents     │───▶│  LightRAG        │───▶│  Knowledge      │
│  (.pdf, .docx,  │    │  Pipeline        │    │  Graph          │
│   .txt, .json)  │    │                  │    │  (Local)        │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                              │
                              ▼
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   User Query    │───▶│  Ollama          │───▶│  Response       │
│  (Portuguese)   │    │  (Gemma3:27B)    │    │  (Portuguese)   │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## Key Features

### ✅ **LightRAG as Primary Engine**
- Graph-based knowledge representation
- Entity extraction for Portuguese medical/legal terms
- Relationship mapping between concepts
- Multiple query modes (naive, local, global, hybrid)

### ✅ **Ollama Integration**
- Local LLM inference with Gemma3:27B
- Embedding generation with nomic-embed-text
- No external API dependencies
- Complete data privacy

### ✅ **Portuguese Optimization**
- Specialized entity types:
  - PESSOA (Person)
  - CONDIÇÃO (Medical Condition)
  - MEDICAÇÃO (Medication)
  - CRIME (Crime)
  - INSTITUIÇÃO (Institution)
  - PROCEDIMENTO (Procedure)

### ✅ **Forensic Psychiatry Focus**
- Medical context processing
- Legal context processing
- Psychiatric evaluation support
- Expert report generation
- Case similarity analysis

### ✅ **Multiple Operation Modes**
- **lightrag_only**: Pure LightRAG processing
- **lightrag_primary**: LightRAG with legacy fallback
- **hybrid_comparison**: Compare both systems

## Installation & Setup

### 1. Environment Setup

```bash
# Activate LightRAG environment
.\activate_lightrag.bat

# Or manually:
lightrag_env\Scripts\activate
```

### 2. Ollama Installation

```bash
# Install Ollama (Windows)
# Download from: https://ollama.ai/download

# Start Ollama
ollama serve

# Pull required models
ollama pull gemma2:27b
ollama pull nomic-embed-text
```

### 3. Verify Installation

```bash
# Run integration tests
python test_integrated_system.py

# Check system setup
python main.py setup --check-ollama
```

## Usage

### Interactive Mode

```bash
python main.py interactive
```

**Features:**
- Real-time Portuguese queries
- Context switching (medical, legal, psychiatric)
- Query mode selection (naive, local, global, hybrid)
- System statistics and health monitoring

### Document Processing

```bash
# Process single directory
python main.py process /path/to/documents

# Process recursively
python main.py process /path/to/documents --recursive

# Use specific model
python main.py process /path/to/documents --model gemma2:27b
```

### Single Query

```bash
python main.py query "Quais são os critérios para imputabilidade?" --context legal
```

### Batch Processing

```bash
# Create queries file (one per line)
echo "Como avaliar transtornos de personalidade?" > queries.txt
echo "Procedimentos para perícia psiquiátrica" >> queries.txt

# Process batch
python main.py batch queries.txt --output results.json
```

### Health Check

```bash
python main.py health
```

### Statistics

```bash
python main.py stats
```

## Configuration

### Main Configuration (`config/config.yaml`)

```yaml
# LightRAG Configuration (Primary RAG Engine)
lightrag:
  enabled: true
  working_dir: "./data/lightrag"
  
  # Local LLM Configuration (Ollama)
  llm:
    provider: "ollama"
    model: "gemma2:27b"
    host: "http://localhost:11434"
    timeout: 300
    max_tokens: 32768
    temperature: 0.1
    
  # Local Embedding Configuration  
  embedding:
    provider: "ollama"
    model: "nomic-embed-text"
    host: "http://localhost:11434"
    dimension: 768

# Ollama Configuration
ollama:
  host: "http://localhost:11434"
  timeout: 300
  models:
    llm: "gemma2:27b"
    embedding: "nomic-embed-text"
    backup_llm: "gemma2:9b"

# System Integration
integration:
  default_mode: "lightrag_primary"
  modes:
    lightrag_only:
      enabled: true
      description: "Pure LightRAG with Ollama"
    lightrag_primary:
      enabled: true
      description: "LightRAG primary with legacy fallback"
```

## Query Modes

### 1. Naive Mode
- Simple text matching
- Fastest response
- Basic context retrieval

### 2. Local Mode
- Entity-based local search
- Focuses on immediate relationships
- Good for specific questions

### 3. Global Mode
- Full graph traversal
- Comprehensive context
- Best for complex analysis

### 4. Hybrid Mode (Recommended)
- Combines local and global approaches
- Balanced performance and accuracy
- Optimal for most use cases

## Context Types

### Medical Context
```python
query = "Como avaliar transtornos de personalidade?"
context = "medical"
```

### Legal Context
```python
query = "Quais são os critérios para imputabilidade?"
context = "legal"
```

### Psychiatric Context
```python
query = "Procedimentos para perícia psiquiátrica"
context = "psychiatric"
```

## API Usage

### Create Pipeline

```python
from src.lightrag_integration.forensic_rag_pipeline import create_forensic_pipeline

pipeline = await create_forensic_pipeline(
    llm_model="gemma2:27b",
    mode="lightrag_primary"
)
```

### Process Documents

```python
result = await pipeline.process_document_directory(
    directory_path="/path/to/documents",
    recursive=True
)
```

### Query Knowledge Base

```python
result = await pipeline.query_forensic_knowledge(
    query="Critérios para avaliação de capacidade",
    mode="hybrid",
    context_type="psychiatric"
)
```

### Quick Query

```python
from src.lightrag_integration.forensic_rag_pipeline import quick_forensic_query

response = await quick_forensic_query(
    query="O que caracteriza um transtorno psicótico?",
    context_type="medical",
    llm_model="gemma2:27b"
)
```

## Performance Expectations

### Query Response Times
- **Naive mode**: 2-5 seconds
- **Local mode**: 5-10 seconds
- **Global mode**: 10-30 seconds
- **Hybrid mode**: 8-15 seconds

### Document Processing
- **Small documents** (<1MB): 30-60 seconds
- **Medium documents** (1-5MB): 1-3 minutes
- **Large documents** (>5MB): 3-10 minutes

### System Requirements
- **RAM**: 16GB+ recommended (for Gemma3:27B)
- **Storage**: 50GB+ for models and data
- **CPU**: Modern multi-core processor
- **GPU**: Optional but recommended for faster inference

## Troubleshooting

### Ollama Issues

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Restart Ollama
ollama serve

# Check model availability
ollama list
```

### Model Installation

```bash
# Install primary model
ollama pull gemma2:27b

# Install embedding model
ollama pull nomic-embed-text

# Install backup model (optional)
ollama pull gemma2:9b
```

### LightRAG Issues

```bash
# Activate correct environment
lightrag_env\Scripts\activate

# Verify LightRAG installation
python -c "from lightrag import LightRAG; print('LightRAG available')"

# Check working directory
python main.py stats
```

### Performance Issues

1. **Slow queries**: Use lighter model (gemma2:9b)
2. **Memory issues**: Reduce context window in config
3. **Storage issues**: Clear old LightRAG data

```bash
# Clear LightRAG storage
python -c "from src.lightrag_integration.lightrag_manager import LightRAGManager; m = LightRAGManager(); m.clear_storage()"
```

## System Status

### ✅ **Completed Features**
- LightRAG integration with Ollama
- Portuguese optimization for forensic psychiatry
- Multiple query modes and contexts
- Document processing pipeline
- Interactive command-line interface
- Comprehensive configuration system
- Health monitoring and statistics
- Integration tests

### 🔄 **Current Capabilities**
- **Local-only operation** (no external APIs)
- **Graph-based knowledge representation**
- **Brazilian Portuguese medical/legal terminology**
- **Forensic psychiatry specialized processing**
- **Multiple operation modes**
- **Real-time query processing**

### 🎯 **Ready for Production**
- Complete system integration
- Comprehensive testing
- Documentation and examples
- Performance optimization
- Error handling and logging

## Support

For issues or questions:

1. Check the troubleshooting guide above
2. Run system health check: `python main.py health`
3. Run integration tests: `python test_integrated_system.py`
4. Check logs in `logs/forensic_rag.log`

## License

This system is designed for research and educational purposes in forensic psychiatry and legal medicine.

---

**🎉 System Ready for Brazilian Portuguese Forensic Psychiatry Analysis!** 
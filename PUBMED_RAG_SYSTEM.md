# Pre-populated Forensic RAG System with PubMed Integration

## Overview

This document describes the complete pre-populated Forensic RAG (Retrieval-Augmented Generation) system that integrates PubMed medical literature with Brazilian Portuguese forensic psychiatry capabilities. The system combines international medical evidence with Brazilian legal and medical frameworks to support forensic psychiatric evaluations.

## System Architecture

### Core Components

1. **Medical Knowledge Pipeline** (`src/lightrag_integration/medical_knowledge_pipeline.py`)
   - Fetches PubMed medical literature
   - Formats articles for Brazilian Portuguese context
   - Native Ollama integration with `gemma3:27b` LLM
   - Supports forensic psychiatry specialization

2. **Forensic RAG Pipeline** (`src/lightrag_integration/forensic_rag_pipeline.py`)
   - Main RAG system with dual-level retrieval
   - 4 query modes: naive, local, global, hybrid
   - Native Ollama embedding with `nomic-embed-text`
   - Patient-specific instances with LGPD compliance

3. **Build System** (`build_prepopulated_rag.py`)
   - Automated system construction
   - PubMed data population
   - Brazilian context integration
   - Portuguese query testing

## Features

### ✅ **PubMed Integration**
- **23 forensic psychiatry topics** covering:
  - Risk assessment instruments (HCR-20, PCL-R, VRAG)
  - Forensic evaluation methods
  - Violence prediction models
  - Competency and responsibility evaluation
  - Psychiatric disorders in forensic context

- **Automated fetching** with API rate limiting
- **Portuguese formatting** for Brazilian medical context
- **PMID tracking** for citation purposes

### ✅ **Brazilian Portuguese Support**
- **Enhanced medical topics** including Portuguese terms:
  - "avaliação psiquiátrica forense"
  - "perícia psiquiátrica"
  - "imputabilidade penal"
  - "transtornos de personalidade antisocial"

- **Legal framework integration**:
  - CFM Resolution 1.958/2010
  - Brazilian Penal Code Article 26
  - ABP guidelines for forensic evaluation

- **Query processing** in Brazilian Portuguese
- **Response generation** following Brazilian medical terminology

### ✅ **Native Ollama Integration**
- **No HTTP API calls** - direct LightRAG integration
- **Gemma3:27b** for text generation in Portuguese
- **Nomic-embed-text** for semantic embeddings
- **Optimized performance** with local processing

## Available Existing Files

The system leverages multiple existing components:

```
✅ transcriptioncode/fetch_pubmed.py          - Basic PubMed fetching
✅ transcriptioncode/pubmed_to_rag.py         - PubMed to RAG integration
✅ transcriptioncode/biobert_embedding.py     - Medical text embeddings
✅ src/lightrag_integration/forensic_rag_pipeline.py - Forensic RAG pipeline
✅ src/lightrag_integration/medical_knowledge_pipeline.py - Medical knowledge pipeline
```

## Usage Instructions

### 1. Build the Pre-populated System

```python
python build_prepopulated_rag.py
```

This will:
- Fetch PubMed articles for forensic psychiatry topics
- Add Brazilian legal and medical context
- Test Portuguese query processing
- Generate build summary

### 2. Load and Use the System

```python
from src.lightrag_integration.forensic_rag_pipeline import ForensicRAGPipeline

# Initialize the pre-populated system
pipeline = ForensicRAGPipeline(
    working_dir="./data/lightrag/prepopulated_forensic"
)
await pipeline.initialize_async()

# Query in Brazilian Portuguese
response = await pipeline.query_hybrid_retrieval(
    "Quais são os principais instrumentos de avaliação de risco em psiquiatria forense?"
)
```

### 3. Available Query Modes

```python
# Naive search - simple text matching
response = await pipeline.query_naive_search(query)

# Local retrieval - entity-based search
response = await pipeline.query_local_retrieval(query)

# Global retrieval - high-level thematic search
response = await pipeline.query_global_retrieval(query)

# Hybrid retrieval - combines all approaches (recommended)
response = await pipeline.query_hybrid_retrieval(query)
```

## Sample Brazilian Portuguese Queries

The system is optimized for queries such as:

1. **Risk Assessment**:
   - "Quais são os principais instrumentos de avaliação de risco em psiquiatria forense?"
   - "Como funciona o HCR-20 na avaliação de risco de violência?"

2. **Legal Framework**:
   - "Qual é o marco legal para perícia psiquiátrica no Brasil?"
   - "Como avaliar a imputabilidade penal segundo o Código Penal brasileiro?"

3. **Clinical Evaluation**:
   - "Como diagnosticar transtorno de personalidade antisocial em contexto forense?"
   - "Quais são os critérios do CFM para perícia psiquiátrica?"

4. **Security Measures**:
   - "O que são medidas de segurança no sistema penal brasileiro?"
   - "Quais são as diretrizes da ABP para avaliação de risco de violência?"

## System Configuration

### Default Settings

```python
config = {
    "working_dir": "./data/lightrag/prepopulated_forensic",
    "llm_model": "gemma3:27b",
    "embedding_model": "nomic-embed-text",
    "articles_per_topic": 5-10,  # Configurable
    "chunk_token_size": 1200,
    "entity_extract_max_gleaning": 2,
    "languages": ["Portuguese (Brazilian)", "English"],
    "domain": "Forensic Psychiatry"
}
```

### Performance Optimizations

- **Batch processing** for PubMed data insertion
- **Async operations** for concurrent processing
- **Memory management** with selective loading
- **API rate limiting** for PubMed compliance

## Content Structure

### Medical Literature Format

```
LITERATURA MÉDICA INTERNACIONAL
Área: Psiquiatria Forense
Tópico: forensic psychiatry assessment

Título: [Article Title]
PMID: [PubMed ID]
Ano: [Publication Year]

Resumo:
[Abstract content...]

Fonte: PubMed/MEDLINE
Categoria: Evidência Científica Internacional
Relevância: Psiquiatria Forense, Avaliação de Risco, Perícia Médica
```

### Brazilian Context Format

```
CONTEXTO BRASILEIRO - PSIQUIATRIA FORENSE
Documento: [Document Number]
Jurisdição: Brasil
Área: Medicina Legal e Psiquiatria Forense

[Brazilian legal/medical content...]

Fonte: Legislação e Diretrizes Brasileiras
Categoria: Marco Legal Nacional
Aplicabilidade: Sistema Judiciário Brasileiro
```

## Integration with V2RT System

The pre-populated RAG system integrates with the broader V2RT forensic psychiatry system:

1. **Pre-consultation**: Medical knowledge for background context
2. **Post-consultation**: Integration with patient transcripts
3. **Report generation**: Evidence-based HCR-20 assessments
4. **Interactive queries**: Doctor follow-up questions

## Technical Specifications

### Dependencies
- **LightRAG-HKU** v1.3.9+ with native Ollama support
- **Ollama** with Gemma3:27b and nomic-embed-text models
- **Python 3.8+** with asyncio support
- **Requests** for PubMed API integration

### Storage
- **Vector database**: Nano-VectorDB (built into LightRAG)
- **Entity storage**: JSON-based entity and relationship graphs
- **Document storage**: Full text with metadata
- **Cache**: LLM response caching for performance

### Performance
- **Build time**: ~10-30 minutes depending on article count
- **Query response**: 2-10 seconds depending on complexity
- **Memory usage**: ~2-4GB during build, ~1GB runtime
- **Storage space**: ~500MB-2GB depending on content volume

## Troubleshooting

### Common Issues

1. **PubMed API Limits**:
   - Solution: Reduce `articles_per_topic` or add delays
   - Implement exponential backoff for rate limiting

2. **Ollama Connection**:
   - Ensure Ollama is running with required models
   - Verify model availability: `ollama list`

3. **Memory Issues**:
   - Reduce batch sizes for document insertion
   - Use selective loading for large datasets

4. **Portuguese Query Issues**:
   - Ensure proper UTF-8 encoding
   - Verify Portuguese language support in LLM

## Future Enhancements

### Planned Features
1. **BioBERT Portuguese embeddings** for better medical text understanding
2. **Automatic translation** for Portuguese PubMed queries
3. **Citation generation** with proper academic formatting
4. **Version control** for content updates
5. **API endpoints** for external system integration

### Scalability
- **Distributed processing** for large-scale builds
- **Cloud deployment** options
- **Multi-language support** expansion
- **Real-time updates** from PubMed feeds

## Conclusion

The Pre-populated Forensic RAG System provides a comprehensive, evidence-based foundation for forensic psychiatric evaluations in the Brazilian context. By combining international medical literature with local legal frameworks, it enables informed, culturally appropriate assessments while maintaining scientific rigor.

The system is ready for production use and can be easily extended or customized for specific institutional needs while maintaining compliance with Brazilian medical and legal standards. 
# Troubleshooting Guide

This guide helps resolve common installation and dependency issues for the Forensic Psychiatry RAG System.

## Common Issues and Solutions

### 1. ChromaDB Version Conflicts

**Problem**: ChromaDB version conflicts with other packages
```
embedchain 0.1.128 requires chromadb<0.6.0,>=0.5.10, but you have chromadb 1.0.12 which is incompatible.
```

**Solution**: 
- Use the specific ChromaDB version in requirements.txt: `chromadb==0.4.22`
- If you need a newer version, update other conflicting packages first

### 2. PyTorch Installation Issues

**Problem**: PyTorch installation fails or wrong version installed

**Solution**:
```bash
# For CPU-only installation
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# For CUDA support (replace cu121 with your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. spaCy Portuguese Model Issues

**Problem**: Portuguese language model not found
```
OSError: [E050] Can't find model 'pt_core_news_lg'
```

**Solution**:
```bash
# Install the Portuguese model
python -m spacy download pt_core_news_lg

# If that fails, try downloading manually
python -m spacy download pt_core_news_sm  # Smaller model as fallback
```

### 4. Build Tools Required (Windows)

**Problem**: 
```
Microsoft Visual C++ 14.0 is required. Get it with "Build Tools for Visual Studio"
```

**Solution**:
1. Download Visual Studio Build Tools from [Microsoft](https://visualstudio.microsoft.com/downloads/)
2. Install "Desktop development with C++" workload
3. Restart your computer
4. Try installation again

### 5. Memory Issues During Installation

**Problem**: Out of memory during model downloads

**Solution**:
```bash
# Use smaller models initially
pip install sentence-transformers[all] --no-deps
pip install transformers --no-deps

# Download models separately with memory management
python -c "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('neuralmind/bert-base-portuguese-cased')"
```

### 6. Network/Proxy Issues

**Problem**: Cannot download models or packages

**Solution**:
```bash
# Use alternative package index
pip install -r requirements.txt -i https://pypi.org/simple/

# For Hugging Face models, set proxy if needed
export HTTPS_PROXY=http://your-proxy:port
export HTTP_PROXY=http://your-proxy:port
```

## Step-by-Step Clean Installation

If you're still having issues, try this clean installation process:

### 1. Create Fresh Virtual Environment
```bash
# Remove existing environment
rm -rf venv/

# Create new environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Upgrade pip and setuptools
```bash
python -m pip install --upgrade pip setuptools wheel
```

### 3. Install Core Dependencies First
```bash
# Install PyTorch first
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install transformers
pip install transformers>=4.30.0

# Install sentence-transformers
pip install sentence-transformers>=2.2.0
```

### 4. Install Remaining Dependencies
```bash
pip install -r requirements.txt
```

### 5. Install Portuguese Model
```bash
python -m spacy download pt_core_news_lg
```

## Alternative Installation Methods

### Using Conda (Recommended for Windows)
```bash
# Create conda environment
conda create -n forensic_rag python=3.9
conda activate forensic_rag

# Install PyTorch via conda
conda install pytorch torchvision torchaudio cpuonly -c pytorch

# Install other dependencies
pip install -r requirements.txt
```

### Using Docker
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -m spacy download pt_core_news_lg

COPY . .
CMD ["python", "setup.py"]
```

## Verification Commands

After installation, verify everything works:

```python
# Test imports
import torch
print(f"PyTorch: {torch.__version__}")

import transformers
print(f"Transformers: {transformers.__version__}")

import spacy
nlp = spacy.load("pt_core_news_lg")
print("Portuguese model loaded successfully")

import chromadb
print(f"ChromaDB: {chromadb.__version__}")

import networkx
print(f"NetworkX: {networkx.__version__}")
```

## Getting Help

If you're still experiencing issues:

1. **Check Python version**: Ensure you're using Python 3.8+
2. **Check system requirements**: Ensure you have enough disk space (at least 5GB)
3. **Check internet connection**: Some models require downloading large files
4. **Check system architecture**: Ensure you're using the correct PyTorch version for your system

## Common Error Messages and Solutions

| Error | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'spacy'` | `pip install spacy` |
| `OSError: [E050] Can't find model` | `python -m spacy download pt_core_news_lg` |
| `ImportError: cannot import name 'BertTokenizer'` | `pip install transformers --upgrade` |
| `RuntimeError: CUDA out of memory` | Use CPU-only installation or reduce batch size |
| `PermissionError: [Errno 13]` | Run as administrator or use `--user` flag |

## Performance Optimization

For better performance on limited hardware:

1. **Use smaller models**:
   - Use `pt_core_news_sm` instead of `pt_core_news_lg`
   - Use smaller transformer models

2. **Reduce batch sizes** in config/config.yaml:
   ```yaml
   performance:
     batch_size: 8  # Reduce from 32
     max_workers: 2  # Reduce from 4
   ```

3. **Use CPU-only installation** if GPU memory is limited

4. **Enable caching** to avoid re-downloading models 
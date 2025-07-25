# V2RT 0.2 - Comprehensive Troubleshooting Guide
## Brazilian Portuguese Forensic Psychiatry RAG System

🔧 **Complete problem-solving guide for installation, configuration, and operational issues**

---

## 📋 Table of Contents

1. [System Overview](#system-overview)
2. [Recently Fixed Issues](#recently-fixed-issues)
3. [Installation & Setup Issues](#installation--setup-issues)
4. [Authentication & Web Interface](#authentication--web-interface)
5. [Backend API Issues](#backend-api-issues)
6. [GPU & Memory Problems](#gpu--memory-problems)
7. [LightRAG & Ollama Integration](#lightrag--ollama-integration)
8. [Video Processing Issues](#video-processing-issues)
9. [Performance & Optimization](#performance--optimization)
10. [Data & Configuration Problems](#data--configuration-problems)
11. [Common Error Messages](#common-error-messages)
12. [Emergency Recovery](#emergency-recovery)

---

## 🎯 System Overview

V2RT 0.2 is a complex system with multiple components:
- **Frontend**: React + TypeScript web interface (Port 3000)
- **Backend**: Flask API server (Port 5001)
- **Ollama**: Local LLM service (Port 11434)
- **GPU Processing**: CUDA-based video and AI processing
- **Database**: SQLite for authentication, JSON for patient data

**System Status**: Production ready with all major integration issues resolved ✅

---

## ✅ Recently Fixed Issues (January 2025)

### **1. Document Format Errors (RESOLVED)**

**Symptoms**: 
```
AttributeError: 'str' object has no attribute 'content'
```

**Root Cause**: String objects being passed instead of proper Document objects

**Solution**: ✅ Fixed - Proper Document object creation throughout pipeline
```python
# Fixed implementation
document_objects.append(Document(
    id=f"{patient_id}_doc_{i}_{uuid.uuid4().hex[:8]}",
    document_type=DocumentType.MEDICAL_RECORD,
    content=doc_content,
    source=f"Patient record {patient_id}",
    date=datetime.now(),
    metadata={"patient_id": patient_id}
))
```

**Verification**: 
```bash
python main.py test --skip-video  # Should complete successfully
```

### **2. Method Call Errors (RESOLVED)**

**Symptoms**:
```
AttributeError: 'ForensicRAGPipeline' object has no attribute 'query_medical_knowledge'
```

**Root Cause**: Incorrect method names in RAG pipeline calls

**Solution**: ✅ Fixed - Corrected method calls throughout system
```python
# BEFORE (broken):
await forensic_pipeline.query_medical_knowledge(query, mode="hybrid")

# AFTER (working):
response_data = await forensic_pipeline.query_hybrid_retrieval(query)
response = response_data.get('response', 'Response not available')
```

**Verification**: Check final report generation completes without method errors

### **3. Authentication Integration (RESOLVED)**

**Symptoms**: No web authentication system, basic access only

**Solution**: ✅ Implemented - Complete role-based authentication system
- Secure bcrypt password hashing
- Session management with automatic expiration
- Role-based access control (5 user levels)
- LGPD-compliant audit logging

**Verification**: Access http://localhost:3000 and login with admin credentials

### **4. Patient Data Contamination (RESOLVED)**

**Symptoms**: Generic template content in reports, hardcoded patient data

**Solution**: ✅ Fixed - Real patient data integration
- Removed all hardcoded "Eduardo" references
- Implemented strict LLM validation
- Patient-specific content generation
- Evidence-based clinical assessments

**Verification**: Generated reports contain patient-specific medical information

---

## 🛠️ Installation & Setup Issues

### **Python Environment Issues**

#### Problem: `pip install` fails with compilation errors
```bash
# Solution: Update pip and setuptools
python -m pip install --upgrade pip setuptools wheel

# For Windows compilation issues
# Install Visual Studio Build Tools 2019+
# Or use conda for problematic packages
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
```

#### Problem: Virtual environment activation fails
```bash
# Windows PowerShell execution policy issue
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# Alternative activation methods
.\venv\Scripts\Activate.ps1  # PowerShell
venv\Scripts\activate.bat    # Command Prompt
```

#### Problem: CUDA not detected
```bash
# Verify CUDA installation
nvidia-smi
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"

# Install CUDA toolkit if missing
# Download from: https://developer.nvidia.com/cuda-toolkit
```

### **Node.js & Frontend Setup**

#### Problem: Node.js version compatibility
```bash
# Check Node.js version (need 18+)
node --version

# Update Node.js
# Download from: https://nodejs.org/
# Or use nvm: nvm install 18 && nvm use 18
```

#### Problem: npm install fails in frontend
```bash
# Clear npm cache and reinstall
cd frontend
rm -rf node_modules package-lock.json
npm cache clean --force
npm install
```

#### Problem: Vite dev server won't start
```bash
# Check port availability
netstat -an | findstr 3000

# Use alternative port
npm run dev -- --port 3001
```

### **Ollama Installation Issues**

#### Problem: Ollama service won't start
```bash
# Windows: Check if service is running
sc query OllamaService

# Start service manually
ollama serve

# Check if models are available
ollama list
```

#### Problem: Models not downloading
```bash
# Clear Ollama cache and re-download
ollama rm gemma3:27b
ollama rm nomic-embed-text
ollama pull gemma3:27b
ollama pull nomic-embed-text

# Check available space (models are large)
dir C:\Users\%USERNAME%\.ollama  # Windows
du -sh ~/.ollama  # Linux/Mac
```

---

## 🔐 Authentication & Web Interface

### **Login Issues**

#### Problem: Default credentials don't work
```bash
# Reset admin user
python src/auth/admin_auth.py --create-user

# Use exact credentials:
# Username: admin
# Password: AdminV2RT@2025!
```

#### Problem: Session expires immediately
**Symptoms**: Redirected to login after successful authentication

**Solution**: Check session configuration
```yaml
# config/config.yaml
authentication:
  session_timeout: 28800  # 8 hours
  secure_cookies: false   # Set to true for HTTPS only
```

#### Problem: CORS errors in browser
**Symptoms**: Network errors, blocked requests in browser console

**Solution**: Verify CORS configuration
```python
# src/app.py should have:
CORS(app, origins=["http://localhost:3000"], supports_credentials=True)
```

### **Frontend Issues**

#### Problem: White screen on frontend
```bash
# Check browser console for errors
# Common fixes:
cd frontend
npm run build  # Rebuild
npm run preview  # Test production build
```

#### Problem: API requests failing
**Symptoms**: Network errors, 404 responses

**Solution**: Verify backend is running
```bash
# Check backend health
curl http://localhost:5001/health

# Restart backend if needed
python src/app.py
```

#### Problem: Upload functionality not working
**Symptoms**: Video upload fails or hangs

**Solution**: Check file size limits and backend processing
```python
# Backend should have proper file handling
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024 * 1024  # 2GB
```

---

## 🔧 Backend API Issues

### **Flask Application Problems**

#### Problem: Import errors when starting backend
```bash
# Common import issues
# Add project root to Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"  # Linux/Mac
set PYTHONPATH=%PYTHONPATH%;%cd%  # Windows

# Or run from project root
python -m src.app
```

#### Problem: Database connection errors
**Symptoms**: Authentication fails, user data not persisting

**Solution**: Check database initialization
```bash
# Recreate authentication database
rm data/auth/users.db  # Remove if corrupted
python src/auth/admin_auth.py --create-user
```

#### Problem: Port 5001 already in use
```bash
# Find process using port
netstat -ano | findstr :5001  # Windows
lsof -i :5001  # Linux/Mac

# Kill process or use different port
# Modify src/app.py: app.run(port=5002)
```

### **API Endpoint Issues**

#### Problem: 500 Internal Server Error
**Symptoms**: API calls return server errors

**Solution**: Check backend logs
```bash
# Enable debug mode
# In src/app.py: app.run(debug=True)

# Check logs directory
cat logs/forensic_rag.log
```

#### Problem: Patient data not loading
**Symptoms**: Empty patient list, missing reports

**Solution**: Verify patient data directory
```bash
# Check patient records exist
ls data/patient_records/
python main.py preconsult examples  # Create sample data
```

---

## 🚀 GPU & Memory Problems

### **CUDA Issues**

#### Problem: Out of memory errors
**Symptoms**: CUDA out of memory during processing

**Solution**: GPU memory optimization
```python
# Manual memory cleanup
python -c "
import torch
torch.cuda.empty_cache()
torch.cuda.synchronize()
print(f'Available VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB')
"
```

#### Problem: GPU not being used
**Symptoms**: Processing very slow, CPU usage high

**Solution**: Verify GPU configuration
```bash
# Check GPU visibility
python -c "
import torch
print(f'CUDA devices: {torch.cuda.device_count()}')
print(f'Current device: {torch.cuda.current_device()}')
print(f'Device name: {torch.cuda.get_device_name()}')
"
```

### **Memory Management**

#### Problem: System running out of RAM
**Symptoms**: System freezes, swap usage high

**Solution**: Adjust batch sizes and model loading
```yaml
# config/config.yaml - Reduce batch sizes
gpu:
  batch_sizes:
    whisper: 4      # Reduce from 8
    embedding: 16   # Reduce from 32
```

#### Problem: Memory leaks during processing
**Symptoms**: Memory usage increases over time

**Solution**: Check GPU memory context managers
```python
# Ensure proper cleanup
from src.utils.gpu_memory_manager import memory_context

with memory_context():
    # Process data here
    pass  # Memory automatically cleaned up
```

---

## 🔗 LightRAG & Ollama Integration

### **Ollama Connection Issues**

#### Problem: Connection refused to Ollama
**Symptoms**: `ConnectionError: ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))`

**Solution**: Verify Ollama service
```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Restart Ollama
ollama serve

# Check Windows services
sc query OllamaService
```

#### Problem: Model not found errors
**Symptoms**: `Model 'gemma3:27b' not found`

**Solution**: Verify model installation
```bash
# List installed models
ollama list

# Install missing models
ollama pull gemma3:27b
ollama pull nomic-embed-text

# Test model
ollama run gemma3:27b "Test message"
```

### **LightRAG Pipeline Issues**

#### Problem: ForensicRAGPipeline initialization fails
**Symptoms**: `forensic_rag available=False`

**Solution**: Check method names and async initialization
```python
# Correct initialization pattern
forensic_rag = ForensicRAGPipeline()
await forensic_rag.initialize_async()  # Note: initialize_async, not initialize
```

#### Problem: Query processing fails
**Symptoms**: Empty responses, method not found errors

**Solution**: Use correct query methods
```python
# Correct method calls (FIXED)
response_data = await pipeline.query_hybrid_retrieval(query)
response = response_data.get('response', 'No response available')
```

---

## 🎥 Video Processing Issues

### **Upload Problems**

#### Problem: Video upload fails immediately
**Symptoms**: Upload progress bar never starts

**Solution**: Check file format and size
```bash
# Supported formats: .mp4, .avi, .mov, .mkv, .wav, .mp3
# Max size: 2GB

# Convert unsupported formats
ffmpeg -i input.avi -c:v libx264 -c:a aac output.mp4
```

#### Problem: Upload succeeds but processing fails
**Symptoms**: File uploads but transcription never completes

**Solution**: Check Whisper model and GPU availability
```python
# Test Whisper directly
python -c "
import whisper
model = whisper.load_model('large-v3')
print('Whisper model loaded successfully')
"
```

### **Transcription Issues**

#### Problem: Poor transcription quality
**Symptoms**: Gibberish or incorrect Portuguese transcription

**Solution**: Audio preprocessing and model selection
```bash
# Check audio quality
ffprobe -i audio_file.wav

# Convert to optimal format
ffmpeg -i input.mp4 -acodec pcm_s16le -ar 16000 -ac 1 output.wav
```

#### Problem: Speaker diarization fails
**Symptoms**: All speech attributed to single speaker

**Solution**: Check PyAnnote Audio installation
```bash
# Install/reinstall PyAnnote Audio
pip uninstall pyannote.audio
pip install pyannote.audio

# May require Hugging Face token for some models
```

---

## ⚡ Performance & Optimization

### **Slow Processing**

#### Problem: Complete workflow takes > 10 minutes
**Expected**: ~5 minutes for complete workflow

**Solution**: GPU optimization and parallel processing
```yaml
# config/config.yaml optimizations
gpu:
  enabled: true
  parallel_processing: true
  batch_optimization: true
```

#### Problem: Web interface slow to load
**Symptoms**: Long loading times, unresponsive UI

**Solution**: Frontend optimization
```bash
cd frontend
npm run build  # Use production build
npm run preview  # Test performance

# Check bundle size
npm run build -- --analyze
```

### **Resource Usage**

#### Problem: High CPU usage when GPU available
**Symptoms**: CPU maxed out, GPU idle

**Solution**: Verify CUDA configuration
```python
# Force GPU usage
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
```

#### Problem: Disk space issues
**Symptoms**: No space left on device

**Solution**: Clean up temporary files
```bash
# Clean up temporary data
rm -rf data/temp/*
rm -rf data/comprehensive_test_output/*
rm -rf logs/*.log.old

# Clean Ollama cache if needed
# Windows: C:\Users\%USERNAME%\.ollama
# Linux: ~/.ollama
```

---

## 📊 Data & Configuration Problems

### **Configuration Issues**

#### Problem: Config file not found
**Symptoms**: `FileNotFoundError: config/config.yaml`

**Solution**: Create default configuration
```bash
# Copy from template or create minimal config
mkdir -p config
cat > config/config.yaml << EOF
lightrag:
  enabled: true
  working_dir: "./data/lightrag"
ollama:
  host: "http://localhost:11434"
  models:
    llm: "gemma3:27b"
    embedding: "nomic-embed-text"
security:
  encryption_enabled: true
  audit_logging: true
EOF
```

#### Problem: Invalid configuration values
**Symptoms**: Configuration errors on startup

**Solution**: Validate configuration format
```bash
# Check YAML syntax
python -c "
import yaml
with open('config/config.yaml', 'r') as f:
    config = yaml.safe_load(f)
    print('Configuration valid')
"
```

### **Data Directory Issues**

#### Problem: Missing data directories
**Symptoms**: `FileNotFoundError` for data paths

**Solution**: Create required directory structure
```bash
mkdir -p data/auth
mkdir -p data/patient_records
mkdir -p data/reports
mkdir -p data/lightrag
mkdir -p data/embeddings
mkdir -p logs
```

#### Problem: Permission denied errors
**Symptoms**: Cannot write to data directories

**Solution**: Fix permissions
```bash
# Linux/Mac
chmod -R 755 data/
chmod -R 755 logs/

# Windows (run as administrator)
icacls data /grant Everyone:F /T
```

---

## ❌ Common Error Messages

### **Authentication Errors**

```
ERROR: Authentication failed for user 'admin'
```
**Solution**: Reset admin password
```bash
python src/auth/admin_auth.py --reset-password
```

```
ERROR: Session expired or invalid
```
**Solution**: Clear browser cookies and login again

### **API Errors**

```
ConnectionError: HTTPSConnectionPool(host='localhost', port=5001)
```
**Solution**: Start backend server
```bash
python src/app.py
```

```
JSONDecodeError: Expecting value: line 1 column 1 (char 0)
```
**Solution**: Check API endpoint returns valid JSON
```bash
curl -X GET http://localhost:5001/api/patients
```

### **GPU Errors**

```
RuntimeError: CUDA out of memory
```
**Solution**: Reduce batch sizes or clear GPU memory
```python
import torch
torch.cuda.empty_cache()
```

```
RuntimeError: No CUDA GPUs are available
```
**Solution**: Install CUDA drivers and verify installation
```bash
nvidia-smi
```

### **File Processing Errors**

```
UnicodeDecodeError: 'utf-8' codec can't decode
```
**Solution**: Check file encoding and convert if needed
```python
# Convert file to UTF-8
with open('file.txt', 'rb') as f:
    content = f.read()
    decoded = content.decode('latin-1')  # Try different encodings
    
with open('file_utf8.txt', 'w', encoding='utf-8') as f:
    f.write(decoded)
```

---

## 🚨 Emergency Recovery

### **Complete System Reset**

If the system becomes completely unusable:

```bash
# 1. Stop all services
# Kill Ollama, Flask, and Node.js processes

# 2. Reset virtual environment
rm -rf venv/
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
pip install -r requirements.txt

# 3. Reset authentication
rm -rf data/auth/
python src/auth/admin_auth.py --create-user

# 4. Reset frontend
cd frontend
rm -rf node_modules package-lock.json
npm install

# 5. Restart services
ollama serve &
python src/app.py &
cd frontend && npm run dev
```

### **Data Recovery**

#### Backup Important Data
```bash
# Create backup before major changes
tar -czf v2rt_backup_$(date +%Y%m%d).tar.gz \
  data/patient_records/ \
  data/reports/ \
  config/config.yaml \
  data/auth/users.db
```

#### Restore from Backup
```bash
# Extract backup
tar -xzf v2rt_backup_YYYYMMDD.tar.gz

# Verify data integrity
python -c "
import json
import os
for f in os.listdir('data/patient_records/'):
    if f.endswith('.json'):
        with open(f'data/patient_records/{f}') as file:
            json.load(file)  # Validate JSON
        print(f'Valid: {f}')
"
```

### **Performance Reset**

#### Clear All Caches
```bash
# Python cache
find . -type d -name "__pycache__" -exec rm -rf {} +
find . -name "*.pyc" -delete

# GPU cache
python -c "import torch; torch.cuda.empty_cache()"

# Ollama cache (if needed)
ollama rm gemma3:27b
ollama pull gemma3:27b

# Frontend cache
cd frontend
rm -rf node_modules/.cache
```

---

## 📞 Getting Help

### **System Health Check**

Run comprehensive diagnostics:
```bash
# Backend health
python main.py health

# Frontend health (in browser)
# Navigate to http://localhost:3000 and check console

# Complete system test
python main.py test --skip-video
```

### **Log Collection**

Gather logs for troubleshooting:
```bash
# Collect all relevant logs
mkdir -p troubleshooting_logs
cp logs/*.log troubleshooting_logs/
cp data/auth/*.log troubleshooting_logs/ 2>/dev/null || true

# System information
python -c "
import sys, torch, platform
print(f'Python: {sys.version}')
print(f'Platform: {platform.platform()}')
print(f'PyTorch: {torch.__version__}')
print(f'CUDA Available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name()}')
" > troubleshooting_logs/system_info.txt
```

### **Support Checklist**

Before reporting issues:
- [ ] Run system health check
- [ ] Check all services are running (Ollama, Flask, Frontend)
- [ ] Verify GPU is available and working
- [ ] Try with a fresh virtual environment
- [ ] Test with default configuration
- [ ] Collect logs and error messages
- [ ] Note exact steps to reproduce the issue

---

**🔧 V2RT 0.2 Troubleshooting Guide**  
**🚀 Complete Problem-Solving • 🧠 Recent Fixes Applied • 🏥 Production Ready • ⚖️ System Recovery**

*Latest Update: January 2025 - Comprehensive troubleshooting with all recent fixes documented* 
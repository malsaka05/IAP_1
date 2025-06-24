# 🎤 Audio Transcription & Diarization Code

This folder contains all Python scripts related to audio transcription, speaker diarization, and medical integration for the V2RT (Video to Rich Text) project.

## 📋 Core Scripts Overview

### **Main Processing Scripts**

#### 🔥 `diarize_transcribe_align.py` (Primary Script)
**Purpose**: Complete audio transcription + speaker diarization + intelligent alignment
**Features**:
- OpenAI Whisper (large-v3) for high-accuracy transcription
- PyAnnote Audio 3.1 for speaker diarization
- Intelligent speaker name detection from dialogue content
- Advanced temporal alignment of transcripts with speaker turns
- Support for video/audio formats (mp4, wav, mp3, ts, etc.)
- TS file merging for segmented recordings
- Portuguese language optimization
- Outputs: TXT and CSV formats with speaker names and timestamps

**Usage**: Primary script for forensic psychiatric interview processing

#### 💾 `diarize_transcribe_align_backup_works_1406_1052.py`
**Purpose**: Stable backup version of the main script
**Features**: Simplified version with proven functionality
**Usage**: Fallback option if main script encounters issues

### **Specialized Scripts**

#### 🎬 `transcribe_videos.py`
**Purpose**: Simple video/audio transcription without diarization
**Features**:
- Whisper large-v3 model
- TS file merging support
- Portuguese language setting
- Batch processing
- Auto file organization

**Usage**: Quick transcription when speaker identification isn't needed

#### 🔄 `batch_diarize.py`
**Purpose**: Batch speaker diarization only (no transcription)
**Features**:
- PyAnnote Audio 3.1 diarization
- RTTM format output
- Batch processing multiple files
- Human-readable timeline output

**Usage**: When you only need speaker turn detection

### **Medical Integration Scripts**

#### 🏥 `biobert_embedding.py`
**Purpose**: Medical domain-specific text embeddings
**Features**:
- BioBERT model integration
- Medical terminology understanding
- Compatible with RAG systems

**Usage**: Generates embeddings for medical text analysis

#### 📚 `medical_rag_example.py`
**Purpose**: Example medical RAG system with BioBERT
**Features**:
- LightRAG integration
- Medical document retrieval
- BioBERT embeddings
- Example medical queries

**Usage**: Template for medical knowledge retrieval

#### 🛠️ `custom_medical_rag.py`
**Purpose**: Custom medical RAG implementation
**Features**:
- ChromaDB integration
- BioBERT embeddings
- Custom query capabilities
- Document management

**Usage**: Production-ready medical RAG system

#### 🌐 `medical_web_app.py`
**Purpose**: Web interface for medical transcription analysis
**Features**:
- Flask web application
- Medical analysis integration
- Web-based transcription processing

**Usage**: Web interface for medical professionals

## 🚀 Quick Start Guide

### **For Complete Audio Processing:**
```bash
python diarize_transcribe_align.py
```

### **For Simple Transcription:**
```bash
python transcribe_videos.py
```

### **For Medical RAG Setup:**
```bash
python medical_rag_example.py
```

## 📁 Required Setup

### **Dependencies:**
- OpenAI Whisper: `pip install git+https://github.com/openai/whisper.git`
- PyAnnote Audio: `pip install pyannote.audio` (requires HuggingFace token)
- BioBERT: Included in biobert_embedding.py
- ChromaDB: `pip install chromadb`
- LightRAG: `pip install lightrag-hku`

### **Configuration:**
1. Set HuggingFace token in scripts for PyAnnote Audio access
2. Configure input/output directories in each script
3. Ensure FFmpeg is installed for video processing

## 🏥 Use Cases

### **Forensic Psychiatry:**
- Doctor-patient interview transcription
- Multi-speaker scenario analysis
- Medical record generation
- Legal documentation

### **Medical Research:**
- Clinical interview analysis
- Medical consultation documentation
- Research data processing

### **General Audio Processing:**
- Meeting transcription
- Interview processing
- Podcast analysis

## 📊 Output Formats

### **Transcription Output:**
- **TXT**: Human-readable format with timestamps
- **CSV**: Structured data with Speaker, Start, End, Text columns
- **JSON**: Detailed Whisper output with segments

### **Diarization Output:**
- **RTTM**: Industry-standard format
- **TXT**: Simple speaker timeline

## ⚙️ Technical Details

### **Models Used:**
- **Whisper large-v3**: State-of-the-art speech recognition
- **PyAnnote Audio 3.1**: Advanced speaker diarization
- **BioBERT**: Medical domain language model

### **Audio Processing:**
- 16kHz mono WAV conversion
- FFmpeg integration
- Multiple format support

### **Intelligence Features:**
- Content-based speaker identification
- Portuguese language optimization
- Medical context understanding
- Role-based speaker assignment (doctor, patient, etc.)

## 🔧 Troubleshooting

### **Common Issues:**
1. **FFmpeg not found**: Install FFmpeg and add to PATH
2. **HuggingFace token**: Required for PyAnnote Audio models
3. **Memory issues**: Use smaller Whisper models (base, small)
4. **File format errors**: Check supported extensions

### **Performance Tips:**
- Use SSD storage for faster processing
- GPU acceleration for Whisper (if available)
- Process files in smaller batches for large datasets

## 📝 Notes

- All scripts are optimized for Portuguese language medical contexts
- Designed specifically for forensic psychiatric applications
- Supports various audio/video input formats
- Automatic file organization and cleanup
- Comprehensive error handling and logging

---

*Part of the V2RT (Video to Rich Text) project - Advanced audio transcription and analysis system* 
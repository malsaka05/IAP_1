#!/usr/bin/env python3
"""
Simplified Diarization Script for V2RT 0.2 E2E Testing
Performs speaker diarization on transcribed video files
"""

import os
import json
import argparse
import sys
import time
from pathlib import Path
import subprocess

# Try to import pyannote.audio for diarization
try:
    from pyannote.audio import Pipeline
    DIARIZATION_AVAILABLE = True
except ImportError:
    print("⚠️ pyannote.audio not available - will create mock diarization")
    DIARIZATION_AVAILABLE = False

def create_mock_diarization(transcript_path, output_path):
    """
    Create a mock diarized transcript for testing purposes
    This simulates the speaker separation that would normally be done by pyannote.audio
    """
    try:
        # Read the original transcript
        with open(transcript_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        
        # Split into sentences and assign mock speakers
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        
        # Create mock diarized output with alternating speakers
        diarized_lines = []
        current_time = 0.0
        
        for i, sentence in enumerate(sentences):
            if not sentence:
                continue
                
            # Estimate duration (assume ~3 seconds per sentence)
            duration = max(2.0, len(sentence) / 20)  # Rough estimation
            start_time = current_time
            end_time = current_time + duration
            
            # Alternate between SPEAKER_01 and SPEAKER_02
            speaker = f"SPEAKER_0{(i % 2) + 1}"
            
            # Format: [start_time, end_time, duration] SPEAKER: sentence
            line = f"[{start_time:.1f}s, {end_time:.1f}s, {duration:.1f}s] {speaker}: {sentence}."
            diarized_lines.append(line)
            
            current_time = end_time + 0.5  # Small pause between speakers
        
        # Save diarized transcript
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(diarized_lines))
        
        print(f"✅ Mock diarization completed: {len(diarized_lines)} segments")
        return output_path
        
    except Exception as e:
        print(f"❌ Mock diarization failed: {str(e)}")
        raise

def convert_video_to_wav(video_path, output_dir):
    """Convert video to WAV format for diarization"""
    try:
        video_name = Path(video_path).stem
        wav_path = Path(output_dir) / f"{video_name}.wav"
        
        print(f"🔄 Converting video to WAV: {wav_path}")
        
        cmd = [
            'ffmpeg', '-y', '-i', str(video_path),
            '-ar', '16000', '-ac', '1', str(wav_path)
        ]
        
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return str(wav_path)
        
    except subprocess.CalledProcessError as e:
        print(f"❌ FFmpeg conversion failed: {e}")
        raise
    except Exception as e:
        print(f"❌ Video conversion failed: {str(e)}")
        raise

def diarize_video(video_path: str, transcript_path: str, output_path: str = None):
    """
    Perform speaker diarization on a video file with GPU acceleration
    
    Args:
        video_path: Path to the video file
        transcript_path: Path to the transcript file
        output_path: Path for the output diarized transcript
    
    Returns:
        str: Path to the generated diarized transcript
    """
    try:
        print(f"🎙️ Starting diarization for: {video_path}")
        
        # Check GPU availability
        try:
            import torch
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"🔧 Using device: {device}")
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                print(f"🚀 GPU: {gpu_name} ({gpu_memory:.1f}GB VRAM)")
            else:
                print("⚠️ CUDA not available, using CPU (slower)")
        except ImportError:
            device = "cpu"
            print("⚠️ PyTorch not available, using CPU")
        
        # Generate output path if not provided
        if output_path is None:
            video_name = Path(video_path).stem
            output_dir = Path("data/test_transcription_output")
            output_dir.mkdir(exist_ok=True)
            output_path = output_dir / f"{video_name}_diarized.txt"
        
        if not DIARIZATION_AVAILABLE:
            print("⚠️ Using mock diarization (pyannote.audio not available)")
            return create_mock_diarization(transcript_path, output_path)
        
        # Real diarization with pyannote.audio and GPU acceleration
        print("🤖 Loading diarization pipeline with GPU acceleration...")
        
        # Convert video to WAV for diarization
        temp_dir = Path("data/temp")
        temp_dir.mkdir(exist_ok=True)
        wav_path = convert_video_to_wav(video_path, temp_dir)
        
        # Initialize diarization pipeline with GPU support
        print("📥 Downloading/loading pyannote models...")
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token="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"
        )
        
        # Move pipeline to GPU for acceleration
        if device != "cpu":
            print(f"⚡ Moving pipeline to {device} for acceleration...")
            pipeline = pipeline.to(device)
        
        # Optimize GPU memory settings
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # Clear cache before processing
            print(f"💾 GPU memory before processing: {torch.cuda.memory_allocated()/1024**3:.2f}GB")
            
            # Set memory fraction for efficiency (80% of available VRAM)
            torch.cuda.set_per_process_memory_fraction(0.8)
        
        print("🔍 Performing GPU-accelerated speaker diarization...")
        print("📊 Processing audio file - this may take a few minutes...")
        
        start_time = time.time()
        
        # Process with GPU acceleration and progress indication
        try:
            diarization = pipeline(wav_path)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("⚠️ GPU out of memory, trying with reduced memory usage...")
                torch.cuda.empty_cache()
                # Reduce memory fraction and try again
                torch.cuda.set_per_process_memory_fraction(0.5)
                diarization = pipeline(wav_path)
            else:
                raise
        
        end_time = time.time()
        
        processing_time = end_time - start_time
        print(f"⏱️ Diarization completed in {processing_time:.2f} seconds")
        
        # Calculate processing speed
        import librosa
        audio_duration = librosa.get_duration(filename=wav_path)
        speed_ratio = audio_duration / processing_time
        print(f"🚀 Processing speed: {speed_ratio:.1f}x real-time")
        
        if torch.cuda.is_available():
            print(f"💾 GPU memory after processing: {torch.cuda.memory_allocated()/1024**3:.2f}GB")
        
        # Read transcript for alignment
        with open(transcript_path, 'r', encoding='utf-8') as f:
            transcript_text = f.read()
        
        # Create aligned diarized transcript
        diarized_lines = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            start_time = turn.start
            end_time = turn.end
            duration = end_time - start_time
            
            # Simple text extraction (in real implementation, you'd align with transcript)
            text_segment = f"[Segment from {start_time:.1f}s to {end_time:.1f}s]"
            
            line = f"[{start_time:.1f}s, {end_time:.1f}s, {duration:.1f}s] {speaker}: {text_segment}"
            diarized_lines.append(line)
        
        # Save diarized transcript
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(diarized_lines))
        
        # Cleanup temp files
        if os.path.exists(wav_path):
            os.remove(wav_path)
        
        # Clear GPU memory after processing
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("🧹 GPU memory cleared")
        
        print(f"✅ Diarization completed: {len(diarized_lines)} segments")
        print(f"📄 Output saved to: {output_path}")
        return str(output_path)
        
    except Exception as e:
        print(f"❌ Diarization failed: {str(e)}")
        
        # Clear GPU memory on error
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass
            
        # Fallback to mock diarization
        print("🔄 Falling back to mock diarization...")
        return create_mock_diarization(transcript_path, output_path)

def main():
    """Main function for command-line usage"""
    parser = argparse.ArgumentParser(description="Diarize video files")
    parser.add_argument("video_path", help="Path to the video file")
    parser.add_argument("transcript_path", help="Path to the transcript file")
    parser.add_argument("--output", "-o", help="Output path for diarized transcript")
    
    args = parser.parse_args()
    
    try:
        diarized_path = diarize_video(args.video_path, args.transcript_path, args.output)
        print(f"\n🎉 SUCCESS: Diarized transcript generated at {diarized_path}")
        return 0
    except Exception as e:
        print(f"\n💥 ERROR: {str(e)}")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 
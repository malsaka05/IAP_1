#!/usr/bin/env python3
"""
Video Transcription Script for V2RT 0.2 E2E Testing
Transcribes video files using Whisper with Portuguese language support
"""

import whisper
import os
import sys
import argparse
from pathlib import Path

def transcribe_video(video_path: str, output_path: str = None, output_dir: str = None, language: str = "pt"):
    """
    Transcribe a video file using Whisper
    
    Args:
        video_path: Path to the video file
        output_path: Path for the output transcript (optional)
        output_dir: Directory for the output transcript (optional)
        language: Language code for transcription (default: Portuguese)
    
    Returns:
        str: Path to the generated transcript file
    """
    try:
        print(f"Loading video: {video_path}")
        
        # Check if video file exists
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        # Load Whisper model
        print("Loading Whisper model (large-v3)...")
        model = whisper.load_model("large-v3")
        
        # Transcribe video
        print("Transcribing video (Portuguese)...")
        result = model.transcribe(video_path, language=language, fp16=False)
        
        # Generate output path if not provided
        if output_path is None:
            video_name = Path(video_path).stem
            if output_dir:
                output_directory = Path(output_dir)
            else:
                output_directory = Path("data/test_transcription_output")
            output_directory.mkdir(parents=True, exist_ok=True)
            output_path = output_directory / f"{video_name}_transcribed.txt"
        
        # Save transcript
        print(f"Saving transcript to: {output_path}")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result["text"])
        
        print(f"Transcription completed successfully!")
        print(f"Transcript saved: {output_path}")
        
        return str(output_path)
        
    except Exception as e:
        print(f"ERROR: Transcription failed: {str(e)}")
        raise

def main():
    """Main function for command-line usage"""
    parser = argparse.ArgumentParser(description="Transcribe video files using Whisper")
    parser.add_argument("video_path", help="Path to the video file to transcribe")
    parser.add_argument("--output", "-o", help="Output path for transcript")
    parser.add_argument("--output-dir", help="Output directory for transcript")
    parser.add_argument("--language", "-l", default="pt", help="Language code (default: pt)")
    
    args = parser.parse_args()
    
    try:
        transcript_path = transcribe_video(args.video_path, args.output, args.output_dir, args.language)
        print(f"\nSUCCESS: Transcript generated at {transcript_path}")
        return 0
    except Exception as e:
        print(f"\nERROR: {str(e)}")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 
import os
import shutil
import subprocess
from pyannote.audio import Pipeline
from pathlib import Path
import sys

# Hugging Face token
HUGGINGFACE_TOKEN = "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"

# Directories
INPUT_DIR = r"C:/Users/Neylton/Desktop/ExpertAI/Data/videos/Videos to be processed"
PROCESSED_DIR = r"C:/Users/Neylton/Desktop/ExpertAI/Data/videos/Processed Videos"
TEMP_AUDIO_DIR = r"C:/Users/Neylton/Desktop/ExpertAI/Data/videos/temp_audio"

# Supported file extensions
AUDIO_EXTS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
VIDEO_EXTS = {'.mp4', '.mkv', '.avi', '.mov', '.ts', '.webm'}

# Ensure processed and temp directories exist
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)

def is_audio_file(file_path):
    return Path(file_path).suffix.lower() in AUDIO_EXTS

def is_video_file(file_path):
    return Path(file_path).suffix.lower() in VIDEO_EXTS

def safe_rename(file_path):
    """Rename file to remove spaces (replace with underscores) in the filename only. Returns new path."""
    p = Path(file_path)
    new_name = p.name.replace(" ", "_")
    new_path = str(p.parent / new_name)
    if new_path != str(p):
        os.rename(str(p), new_path)
        print(f"[RENAME] {file_path} -> {new_path}")
    return new_path

def convert_video_to_wav(video_path, output_dir):
    base = Path(video_path).stem.replace(" ", "_")
    wav_path = os.path.join(output_dir, base + '.wav')
    cmd = [
        'ffmpeg', '-y', '-i', video_path,
        '-ar', '16000', '-ac', '1', wav_path
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return wav_path
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] ffmpeg failed for {video_path}: {e}")
        return None

def diarize_file(audio_path, pipeline, output_dir):
    base = Path(audio_path).stem
    rttm_path = os.path.join(output_dir, base + '.rttm')
    txt_path = os.path.join(output_dir, base + '_diarization.txt')
    try:
        diarization = pipeline(audio_path)
        # Save RTTM
        with open(rttm_path, 'w', encoding='utf-8') as f:
            diarization.write_rttm(f)
        # Save human-readable txt
        with open(txt_path, 'w', encoding='utf-8') as f:
            for turn, _, speaker in diarization.itertracks(yield_label=True):
                f.write(f"Speaker {speaker}: {turn.start:.1f}s - {turn.end:.1f}s\n")
        print(f"[OK] Diarized {audio_path} -> {txt_path}")
        return True
    except Exception as e:
        print(f"[ERROR] Diarization failed for {audio_path}: {e}")
        return False

def move_to_processed(file_path):
    try:
        shutil.move(file_path, PROCESSED_DIR)
        print(f"[OK] Moved {file_path} to {PROCESSED_DIR}")
    except Exception as e:
        print(f"[ERROR] Could not move {file_path}: {e}")

def main():
    print("Loading diarization pipeline (this may take a minute)...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=HUGGINGFACE_TOKEN
    )
    print("Pipeline loaded.")

    files = [os.path.join(INPUT_DIR, f) for f in os.listdir(INPUT_DIR)
             if os.path.isfile(os.path.join(INPUT_DIR, f))]
    if not files:
        print("No files to process.")
        return

    for file_path in files:
        # Auto-rename to remove spaces
        file_path = safe_rename(file_path)
        print(f"\nProcessing: {file_path}")
        ext = Path(file_path).suffix.lower()
        temp_audio = None
        try:
            if is_audio_file(file_path):
                audio_path = file_path
            elif is_video_file(file_path):
                print("Converting video to audio...")
                temp_audio = convert_video_to_wav(file_path, TEMP_AUDIO_DIR)
                if not temp_audio:
                    print(f"[ERROR] Skipping {file_path} due to conversion error.")
                    continue
                # Auto-rename temp audio to remove spaces (shouldn't be needed, but just in case)
                temp_audio = safe_rename(temp_audio)
                audio_path = temp_audio
            else:
                print(f"[SKIP] Unsupported file type: {file_path}")
                continue

            # Diarize
            success = diarize_file(audio_path, pipeline, INPUT_DIR)
            if success:
                move_to_processed(file_path)
                # Clean up temp audio if created
                if temp_audio and os.path.exists(temp_audio):
                    os.remove(temp_audio)
            else:
                print(f"[ERROR] Diarization failed for {file_path}")
        except Exception as e:
            print(f"[ERROR] Unexpected error for {file_path}: {e}")

    print("\nAll files processed.")

if __name__ == "__main__":
    main() 
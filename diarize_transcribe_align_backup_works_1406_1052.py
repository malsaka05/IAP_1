import os
import shutil
import subprocess
import json
import csv
import whisper
from pyannote.audio import Pipeline
from pathlib import Path
import sys

# SETTINGS
HUGGINGFACE_TOKEN = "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"
WHISPER_MODEL = "large-v3"
INPUT_DIR = r"C:/Users/Neylton/Desktop/ExpertAI/Data/videos/Videos to be processed"
PROCESSED_DIR = r"C:/Users/Neylton/Desktop/ExpertAI/Data/videos/Processed Videos"
TEMP_AUDIO_DIR = r"C:/Users/Neylton/Desktop/ExpertAI/Data/videos/temp_audio"
WHISPER_OUTPUT_DIR = r"C:/Users/Neylton/Desktop/ExpertAI/Data/videos/whisper_output"

AUDIO_EXTS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
VIDEO_EXTS = {'.mp4', '.mkv', '.avi', '.mov', '.ts', '.webm'}

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)
os.makedirs(WHISPER_OUTPUT_DIR, exist_ok=True)

def safe_rename(file_path):
    p = Path(file_path)
    new_name = p.name.replace(" ", "_")
    new_path = str(p.parent / new_name)
    if new_path != str(p):
        os.rename(str(p), new_path)
        print(f"[RENAME] {file_path} -> {new_path}")
    return new_path

def is_audio_file(file_path):
    return Path(file_path).suffix.lower() in AUDIO_EXTS

def is_video_file(file_path):
    return Path(file_path).suffix.lower() in VIDEO_EXTS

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

def run_whisper(audio_path, output_dir, model=WHISPER_MODEL):
    base = Path(audio_path).stem
    json_path = os.path.join(output_dir, base + '.json')
    
    try:
        print(f"Loading Whisper model {model}...")
        whisper_model = whisper.load_model(model)
        
        print("Transcribing audio...")
        result = whisper_model.transcribe(audio_path, verbose=True)
        
        # Save the result as JSON
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"Transcription saved to {json_path}")
        return json_path
        
    except Exception as e:
        print(f"[ERROR] Whisper failed for {audio_path}: {e}")
        return None

def load_whisper_segments(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # Each segment: {"start": float, "end": float, "text": str}
    return data['segments']

def diarize_file(audio_path, pipeline):
    try:
        diarization = pipeline(audio_path)
        return diarization
    except Exception as e:
        print(f"[ERROR] Diarization failed for {audio_path}: {e}")
        return None

def align_and_save(diarization, segments, output_base):
    txt_path = output_base + '_aligned.txt'
    csv_path = output_base + '_aligned.csv'
    # Build a list of (speaker, start, end, text)
    aligned = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        # Find all whisper segments that overlap with this diarization segment
        seg_texts = []
        for seg in segments:
            # If the segment overlaps with the diarization turn
            if seg['end'] > turn.start and seg['start'] < turn.end:
                seg_texts.append(seg['text'].strip())
        text = ' '.join(seg_texts)
        aligned.append((speaker, turn.start, turn.end, text))
    # Write txt
    with open(txt_path, 'w', encoding='utf-8') as f:
        for speaker, start, end, text in aligned:
            f.write(f"Speaker {speaker}: {start:.1f}s - {end:.1f}s\n{text}\n\n")
    # Write csv
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Speaker', 'Start', 'End', 'Text'])
        for speaker, start, end, text in aligned:
            writer.writerow([speaker, f"{start:.1f}", f"{end:.1f}", text])
    print(f"[OK] Aligned transcript saved: {txt_path}, {csv_path}")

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
                temp_audio = safe_rename(temp_audio)
                audio_path = temp_audio
            else:
                print(f"[SKIP] Unsupported file type: {file_path}")
                continue

            # Transcribe
            print("Transcribing with Whisper...")
            whisper_json = run_whisper(audio_path, WHISPER_OUTPUT_DIR)
            if not whisper_json:
                print(f"[ERROR] Skipping {file_path} due to Whisper error.")
                continue
            segments = load_whisper_segments(whisper_json)

            # Diarize
            print("Running diarization...")
            diarization = diarize_file(audio_path, pipeline)
            if diarization is None:
                print(f"[ERROR] Skipping {file_path} due to diarization error.")
                continue

            # Align and save
            output_base = os.path.join(INPUT_DIR, Path(audio_path).stem)
            align_and_save(diarization, segments, output_base)

            move_to_processed(file_path)
            if temp_audio and os.path.exists(temp_audio):
                os.remove(temp_audio)
        except Exception as e:
            print(f"[ERROR] Unexpected error for {file_path}: {e}")

    print("\nAll files processed.")

if __name__ == "__main__":
    main() 
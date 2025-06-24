import whisper
import os
import shutil
import subprocess

# Directories
to_process_dir = r"C:\Users\Neylton\Desktop\ExpertAI\Data\videos\Videos to be processed"
processed_dir = r"C:\Users\Neylton\Desktop\ExpertAI\Data\videos\Processed Videos"
os.makedirs(processed_dir, exist_ok=True)

# Supported video/audio extensions
video_exts = ('.mp4', '.mp3', '.wav', '.m4a', '.aac', '.flac', '.ogg', '.mov', '.mkv')

# Load the large-v3 model
model = whisper.load_model("large-v3")

# List files to process
files = [f for f in os.listdir(to_process_dir) if f.lower().endswith(video_exts)]
ts_files = [f for f in os.listdir(to_process_dir) if f.lower().endswith('.ts')]

if not files and not ts_files:
    print(f"No video or audio files found in {to_process_dir}.")
else:
    # If .ts files are found, merge and process them first
    if ts_files:
        print(f"Found {len(ts_files)} .ts files. Merging...")
        # Sort files for correct order
        ts_files_sorted = sorted(ts_files)
        # Create mylist.txt for ffmpeg
        mylist_path = os.path.join(to_process_dir, 'mylist.txt')
        with open(mylist_path, 'w', encoding='utf-8') as f:
            for ts in ts_files_sorted:
                f.write(f"file '{ts}'\n")
        merged_ts = os.path.join(to_process_dir, 'merged.ts')
        # Merge .ts files
        merge_cmd = [
            'ffmpeg', '-f', 'concat', '-safe', '0', '-i', 'mylist.txt', '-c', 'copy', 'merged.ts'
        ]
        print("Merging .ts files with ffmpeg...")
        subprocess.run(merge_cmd, cwd=to_process_dir, check=True)
        print("Merged .ts files into merged.ts")
        # Convert merged.ts to .wav
        merged_wav = os.path.join(to_process_dir, 'merged.wav')
        convert_cmd = [
            'ffmpeg', '-i', 'merged.ts', '-acodec', 'pcm_s16le', '-ar', '16000', 'merged.wav'
        ]
        print("Converting merged.ts to merged.wav...")
        subprocess.run(convert_cmd, cwd=to_process_dir, check=True)
        print("Converted to merged.wav")
        # Transcribe merged.wav
        print("Transcribing merged.wav...")
        result = model.transcribe(merged_wav, language="pt", fp16=False)
        transcript_name = 'merged.wav.txt'
        transcript_path = os.path.join(processed_dir, transcript_name)
        with open(transcript_path, "w", encoding="utf-8") as f:
            f.write(result["text"])
        # Move merged.ts, merged.wav, and transcript to processed_dir
        shutil.move(merged_ts, os.path.join(processed_dir, 'merged.ts'))
        shutil.move(merged_wav, os.path.join(processed_dir, 'merged.wav'))
        shutil.move(mylist_path, os.path.join(processed_dir, 'mylist.txt'))
        print(f"Processed and moved: merged.ts, merged.wav, and {transcript_name} to {processed_dir}")
        # Remove original .ts files
        for ts in ts_files:
            os.remove(os.path.join(to_process_dir, ts))
        print("Original .ts files removed from processing folder.")
    # Process other video/audio files as before
    files = [f for f in os.listdir(to_process_dir) if f.lower().endswith(video_exts)]
    for filename in files:
        video_path = os.path.join(to_process_dir, filename)
        print(f"Transcribing {filename}...")
        result = model.transcribe(video_path, language="pt", fp16=False)
        transcript_name = filename + ".txt"
        transcript_path = os.path.join(processed_dir, transcript_name)
        with open(transcript_path, "w", encoding="utf-8") as f:
            f.write(result["text"])
        # Move video to processed_dir
        shutil.move(video_path, os.path.join(processed_dir, filename))
        print(f"Processed and moved: {filename} and {transcript_name} to {processed_dir}")
    print("All files processed.")
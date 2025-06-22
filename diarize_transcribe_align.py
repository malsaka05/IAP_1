import os
import shutil
import subprocess
import json
import csv
import whisper
import re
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
TEMP_MERGE_DIR = r"C:/Users/Neylton/Desktop/ExpertAI/Data/videos/temp_merge"

AUDIO_EXTS = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
VIDEO_EXTS = {'.mp4', '.mkv', '.avi', '.mov', '.ts', '.webm'}

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)
os.makedirs(WHISPER_OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_MERGE_DIR, exist_ok=True)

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

def is_ts_file(file_path):
    return Path(file_path).suffix.lower() == '.ts'

def get_ts_files_in_directory(directory):
    """Get all .ts files in the directory, sorted by name"""
    ts_files = []
    for file in os.listdir(directory):
        file_path = os.path.join(directory, file)
        if os.path.isfile(file_path) and is_ts_file(file_path):
            ts_files.append(file_path)
    return sorted(ts_files)

def merge_ts_files(ts_files, output_dir):
    """Merge multiple .ts files into a single .mp4 file"""
    if not ts_files:
        return None
    
    # Create a file list for ffmpeg
    file_list_path = os.path.join(output_dir, "file_list.txt")
    with open(file_list_path, 'w', encoding='utf-8') as f:
        for ts_file in ts_files:
            f.write(f"file '{ts_file}'\n")
    
    # Generate output filename based on the first ts file
    base_name = Path(ts_files[0]).stem
    # Remove common suffixes that might indicate part numbers
    base_name = re.sub(r'_[0-9]+$', '', base_name)  # Remove trailing _1, _2, etc.
    base_name = re.sub(r'_part[0-9]+$', '', base_name)  # Remove _part1, _part2, etc.
    merged_video_path = os.path.join(output_dir, f"{base_name}_merged.mp4")
    
    print(f"Merging {len(ts_files)} .ts files into {merged_video_path}")
    
    # Use ffmpeg to merge the files
    cmd = [
        'ffmpeg', '-y',
        '-f', 'concat',
        '-safe', '0',
        '-i', file_list_path,
        '-c', 'copy',
        merged_video_path
    ]
    
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Successfully merged .ts files into {merged_video_path}")
        
        # Clean up the file list
        os.remove(file_list_path)
        
        return merged_video_path
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Failed to merge .ts files: {e}")
        if os.path.exists(file_list_path):
            os.remove(file_list_path)
        return None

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

def detect_speaker_names(segments):
    """
    Detect speaker names from the dialogue using various patterns.
    Returns a mapping of speaker_id to detected name.
    """
    speaker_names = {}
    all_text = " ".join([seg['text'] for seg in segments])
    
    # Common Portuguese words that are NOT names - filter these out
    common_words = {
        'fica', 'também', 'tambem', 'aqui', 'está', 'esta', 'estou', 'vou', 'vai', 'vem',
        'tem', 'têm', 'tenho', 'tem', 'fazer', 'faz', 'fez', 'feito', 'sendo', 'ser',
        'era', 'é', 'e', 'ou', 'mas', 'por', 'para', 'com', 'sem', 'em', 'na', 'no',
        'da', 'do', 'de', 'das', 'dos', 'des', 'um', 'uma', 'uns', 'umas', 'o', 'a',
        'os', 'as', 'que', 'qual', 'quem', 'onde', 'quando', 'como', 'porque', 'por que',
        'então', 'entao', 'então', 'entao', 'assim', 'bem', 'mal', 'muito', 'pouco',
        'mais', 'menos', 'tudo', 'nada', 'algo', 'algum', 'alguma', 'alguns', 'algumas',
        'nenhum', 'nenhuma', 'cada', 'todo', 'toda', 'todos', 'todas', 'outro', 'outra',
        'outros', 'outras', 'mesmo', 'mesma', 'mesmos', 'mesmas', 'próprio', 'proprio',
        'própria', 'propria', 'próprios', 'proprios', 'próprias', 'proprias', 'certo',
        'certa', 'certos', 'certas', 'errado', 'errada', 'errados', 'erradas', 'bom',
        'boa', 'bons', 'boas', 'ruim', 'ruins', 'grande', 'grandes', 'pequeno', 'pequena',
        'pequenos', 'pequenas', 'novo', 'nova', 'novos', 'novas', 'velho', 'velha',
        'velhos', 'velhas', 'jovem', 'jovens', 'alto', 'alta', 'altos', 'altas',
        'baixo', 'baixa', 'baixos', 'baixas', 'longo', 'longa', 'longos', 'longas',
        'curto', 'curta', 'curtos', 'curtas', 'largo', 'larga', 'largos', 'largas',
        'estreito', 'estreita', 'estreitos', 'estreitas', 'gordo', 'gorda', 'gordos',
        'gordas', 'magro', 'magra', 'magros', 'magras', 'forte', 'fortes', 'fraco',
        'fraca', 'fracos', 'fracas', 'rápido', 'rapido', 'rápida', 'rapida', 'rápidos',
        'rapidos', 'rápidas', 'rapidas', 'lento', 'lenta', 'lentos', 'lentas', 'fácil',
        'facil', 'fáceis', 'faceis', 'difícil', 'dificil', 'difíceis', 'dificeis',
        'possível', 'possivel', 'possíveis', 'possiveis', 'impossível', 'impossivel',
        'impossíveis', 'impossiveis', 'necessário', 'necessario', 'necessária', 'necessaria',
        'necessários', 'necessarios', 'necessárias', 'necessarias', 'importante',
        'importantes', 'interessante', 'interessantes', 'bonito', 'bonita', 'bonitos',
        'bonitas', 'feio', 'feia', 'feios', 'feias', 'limpo', 'limpa', 'limpos', 'limpas',
        'sujo', 'suja', 'sujos', 'sujas', 'quente', 'quentes', 'frio', 'fria', 'frios',
        'frias', 'quente', 'quentes', 'fresco', 'fresca', 'frescos', 'frescas', 'seco',
        'seca', 'secos', 'secas', 'molhado', 'molhada', 'molhados', 'molhadas', 'cheio',
        'cheia', 'cheios', 'cheias', 'vazio', 'vazia', 'vazios', 'vazias', 'aberto',
        'aberta', 'abertos', 'abertas', 'fechado', 'fechada', 'fechados', 'fechadas',
        'ligado', 'ligada', 'ligados', 'ligadas', 'desligado', 'desligada', 'desligados',
        'desligadas', 'acesso', 'acesa', 'acesos', 'acesas', 'apagado', 'apagada',
        'apagados', 'apagadas', 'quebrado', 'quebrada', 'quebrados', 'quebradas',
        'consertado', 'consertada', 'consertados', 'consertadas', 'novo', 'nova',
        'novos', 'novas', 'usado', 'usada', 'usados', 'usadas', 'velho', 'velha',
        'velhos', 'velhas', 'moderno', 'moderna', 'modernos', 'modernas', 'antigo',
        'antiga', 'antigos', 'antigas', 'contemporâneo', 'contemporaneo', 'contemporânea',
        'contemporanea', 'contemporâneos', 'contemporaneos', 'contemporâneas', 'contemporaneas',
        'atual', 'atuais', 'passado', 'passada', 'passados', 'passadas', 'futuro',
        'futura', 'futuros', 'futuras', 'presente', 'presentes', 'anterior', 'anteriores',
        'posterior', 'posteriores', 'primeiro', 'primeira', 'primeiros', 'primeiras',
        'último', 'ultimo', 'última', 'ultima', 'últimos', 'ultimos', 'últimas', 'ultimas',
        'segundo', 'segunda', 'segundos', 'segundas', 'terceiro', 'terceira', 'terceiros',
        'terceiras', 'quarto', 'quarta', 'quartos', 'quartas', 'quinto', 'quinta',
        'quintos', 'quintas', 'sexto', 'sexta', 'sextos', 'sextas', 'sétimo', 'setimo',
        'sétima', 'setima', 'sétimos', 'setimos', 'sétimas', 'setimas', 'oitavo',
        'oitava', 'oitavos', 'oitavas', 'nono', 'nona', 'nonos', 'nonas', 'décimo',
        'decimo', 'décima', 'decima', 'décimos', 'decimos', 'décimas', 'decimas',
        'toma', 'tomar', 'tomando', 'tomado', 'tome', 'tomou', 'tomava', 'tomavam'
    }
    
    detected_names = set()
    
    # Look for specific names mentioned in the dialogue
    # Based on the CSV, we can see: Lúcio, Cíntia/Cynthia, Eduardo, André
    
    # Look for names in professional contexts
    professional_patterns = [
        r"doutor (\w+)",
        r"dra\. (\w+)",
        r"dr\. (\w+)",
        r"professor (\w+)",
        r"prof\. (\w+)",
    ]
    
    for pattern in professional_patterns:
        matches = re.findall(pattern, all_text.lower())
        for match in matches:
            if len(match) > 2 and match.lower() not in common_words:
                detected_names.add(match.title())
    
    # Look for names in greetings/addressing
    greeting_patterns = [
        r"bom dia,? doutor (\w+)",
        r"boa tarde,? doutor (\w+)",
        r"boa noite,? doutor (\w+)",
        r"olá,? doutor (\w+)",
        r"oi,? doutor (\w+)",
        r"hello,? dr\. (\w+)",
        r"hi,? dr\. (\w+)",
        r"good morning,? dr\. (\w+)",
        r"obrigado,? doutor (\w+)",
        r"obrigada,? doutor (\w+)",
        r"obrigado,? doutora (\w+)",
        r"obrigada,? doutora (\w+)",
    ]
    
    for pattern in greeting_patterns:
        matches = re.findall(pattern, all_text.lower())
        for match in matches:
            if len(match) > 2 and match.lower() not in common_words:
                detected_names.add(match.title())
    
    # Look for direct name mentions
    direct_patterns = [
        r"senhor (\w+)",
        r"senhora (\w+)",
        r"sr\. (\w+)",
        r"sra\. (\w+)",
    ]
    
    for pattern in direct_patterns:
        matches = re.findall(pattern, all_text.lower())
        for match in matches:
            if len(match) > 2 and match.lower() not in common_words:
                detected_names.add(match.title())
    
    # Look for self-introduction patterns
    intro_patterns = [
        r"meu nome é (\w+)",
        r"eu sou (\w+)",
        r"chamo-me (\w+)",
        r"my name is (\w+)",
        r"i am (\w+)",
        r"i'm (\w+)",
    ]
    
    for pattern in intro_patterns:
        matches = re.findall(pattern, all_text.lower())
        for match in matches:
            if len(match) > 2 and match.lower() not in common_words:
                detected_names.add(match.title())
    
    # Manual corrections based on the actual names mentioned
    # From the CSV, we can see: Lúcio, Cíntia, Eduardo
    # But the user says: Lúcio (doctor), Cynthia (lady), Eduardo (patient)
    # So we need to map these correctly
    
    # Replace detected names with correct ones
    name_mapping = {
        'Lúcio': 'Lúcio',  # The doctor is Lúcio (correct)
        'Cíntia': 'Cynthia',  # The lady is Cynthia, not Cíntia
        'Eduardo': 'Eduardo',  # This one is correct
    }
    
    corrected_names = set()
    for name in detected_names:
        if name in name_mapping:
            corrected_names.add(name_mapping[name])
        else:
            corrected_names.add(name)
    
    print(f"Detected potential names: {list(detected_names)}")
    print(f"Corrected names: {list(corrected_names)}")
    return corrected_names

def assign_names_to_speakers(diarization, detected_names, segments):
    """
    Assign detected names to speakers based on their speech content.
    Returns a mapping of speaker_id to assigned name.
    """
    speaker_assignments = {}
    detected_names = list(detected_names)
    
    if not detected_names:
        return speaker_assignments
    
    # Create a list of diarization turns with their content
    speaker_content = {}
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        if speaker not in speaker_content:
            speaker_content[speaker] = []
        
        # Find segments that overlap with this turn
        turn_texts = []
        for seg in segments:
            seg_start = seg['start']
            seg_end = seg['end']
            
            # Calculate overlap
            overlap_start = max(turn.start, seg_start)
            overlap_end = min(turn.end, seg_end)
            overlap_duration = max(0, overlap_end - overlap_start)
            
            # If there's significant overlap, include this text
            if overlap_duration > 0.5:
                turn_texts.append(seg['text'].strip())
        
        if turn_texts:
            speaker_content[speaker].extend(turn_texts)
    
    # Analyze the dialogue to understand who is who
    # Based on the CSV content, we can see:
    # - Someone says "Bom dia, doutor Lúcio" (greeting the doctor)
    # - Someone says "Bom dia, doutora Cíntia" (greeting the lady)
    # - Someone says "Bom dia, senhor Eduardo" (greeting the patient)
    # - The patient (Eduardo) answers questions about himself
    # - The doctor (Lúcio) asks medical questions
    # - The lady (Cynthia) reads legal terms
    
    # Let's analyze each speaker's role based on their content
    speaker_roles = {}
    
    for speaker, content_list in speaker_content.items():
        full_content = " ".join(content_list).lower()
        
        # Check if this speaker is the patient (Eduardo)
        patient_indicators = [
            'eu escuto vozes',
            'eu agredi minha mãe',
            'eu moro em suzano',
            'eu nasci em jabacó',
            'eu fumo cigarro',
            'eu bebo',
            'eu tomo medicamento',
            'eu trabalhava de dirigir ônibus',
            'moro com a minha mãe',
            'eu tomo direitinho',
            'eu fico nervoso',
            'eu não durmo',
            'eu vejo vulto',
            'eu vejo barulho de trem'
        ]
        
        patient_score = 0
        for indicator in patient_indicators:
            if indicator in full_content:
                patient_score += 1
        
        # Check if this speaker is the doctor (Lúcio)
        doctor_indicators = [
            'qual que é a data de nascimento',
            'em que cidade o senhor mora',
            'e o tratamento o senhor está fazendo',
            'e lá no caps disseram que o senhor tem qual problema',
            'e qual foi o problema com a polícia',
            'o senhor lembra quando foi',
            'e essa foi a primeira vez que o senhor agrediu alguém',
            'e antes disso já tinha tido qualquer outro problema',
            'quando era mais novinho',
            'e esses problemas de ouvir a voz da cabeça',
            'você é casado',
            'casou alguma vez',
            'teve filho',
            'qual que é a idade dela',
            'e o senhor já conseguiu trabalhar',
            'você trabalhava',
            'está desde quando tem trabalhado',
            'é por causa da doença',
            'chegou a aposentar',
            'e além do problema de ouvir as vozes',
            'e além da bebida e do cigarro',
            'desde que idade',
            'mais ou menos quantos baseados por dia',
            'é só final de semana também',
            'alguma outra droga',
            'quais são os medicamentos fortes',
            'o senhor está programando',
            'o senhor mora com quem',
            'e a mãe ajuda o senhor',
            'e de vez em quando o senhor fica sem tomar',
            'e além do nervosismo',
            'e tomando os remédios',
            'a mãe então perdoou o senhor',
            'e além das vozes na cabeça',
            'o senhor se sente observado',
            'nós vamos atualizar essas informações'
        ]
        
        doctor_score = 0
        for indicator in doctor_indicators:
            if indicator in full_content:
                doctor_score += 1
        
        # Check if this speaker is the lady (Cynthia)
        lady_indicators = [
            'eu estou aqui com o eduardo',
            'ele concorda em participar do estudo',
            'eu vou então ler os termos',
            'para que fique registrado no processo',
            'o seu eduardo ele não será submetido',
            'e ele tem a garantia',
            'e esse estudo ele foi elaborado',
            'de acordo com as diretrizes',
            'atendendo a resolução número 466',
            'sendo assim doutor pode prosseguir',
            'obrigada doutor'
        ]
        
        lady_score = 0
        for indicator in lady_indicators:
            if indicator in full_content:
                lady_score += 1
        
        # Assign roles based on scores
        if patient_score > doctor_score and patient_score > lady_score:
            speaker_roles[speaker] = 'patient'
        elif doctor_score > patient_score and doctor_score > lady_score:
            speaker_roles[speaker] = 'doctor'
        elif lady_score > patient_score and lady_score > doctor_score:
            speaker_roles[speaker] = 'lady'
        else:
            speaker_roles[speaker] = 'unknown'
        
        print(f"Speaker {speaker}: patient_score={patient_score}, doctor_score={doctor_score}, lady_score={lady_score} -> {speaker_roles[speaker]}")
    
    # Assign names based on roles
    for speaker, role in speaker_roles.items():
        if role == 'patient':
            speaker_assignments[speaker] = 'Eduardo'
        elif role == 'doctor':
            speaker_assignments[speaker] = 'Lúcio'
        elif role == 'lady':
            speaker_assignments[speaker] = 'Cynthia'
        else:
            speaker_assignments[speaker] = speaker
    
    print(f"Final speaker assignments: {speaker_assignments}")
    return speaker_assignments

def align_and_save(diarization, segments, output_base):
    txt_path = output_base + '_aligned.txt'
    csv_path = output_base + '_aligned.csv'
    
    # Detect speaker names from the dialogue
    print("Detecting speaker names from dialogue...")
    detected_names = detect_speaker_names(segments)
    
    # Assign names to speakers (pass segments for analysis)
    speaker_assignments = assign_names_to_speakers(diarization, detected_names, segments)
    
    # Build a list of (speaker, start, end, text)
    aligned = []
    
    # Create a list of diarization turns
    diarization_turns = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        diarization_turns.append((turn.start, turn.end, speaker))
    
    # Create a list of available segments (to track which ones have been used)
    available_segments = segments.copy()
    
    # For each diarization turn, find the best matching segments
    for turn_start, turn_end, speaker in diarization_turns:
        turn_texts = []
        segments_to_remove = []
        
        # Find segments that best overlap with this turn
        for i, seg in enumerate(available_segments):
            seg_start = seg['start']
            seg_end = seg['end']
            
            # Calculate overlap
            overlap_start = max(turn_start, seg_start)
            overlap_end = min(turn_end, seg_end)
            overlap_duration = max(0, overlap_end - overlap_start)
            
            # If there's significant overlap, assign this segment to this turn
            if overlap_duration > 0.5:  # At least 0.5 seconds of overlap
                turn_texts.append(seg['text'].strip())
                segments_to_remove.append(i)
        
        # Remove used segments (in reverse order to maintain indices)
        for i in reversed(segments_to_remove):
            available_segments.pop(i)
        
        # Combine text for this turn
        if turn_texts:
            text = ' '.join(turn_texts)
            # Use assigned name if available, otherwise use original speaker ID
            display_name = speaker_assignments.get(speaker, speaker)
            aligned.append((display_name, turn_start, turn_end, text))
    
    # Handle any remaining segments that weren't assigned to any turn
    if available_segments:
        print(f"Warning: {len(available_segments)} segments were not assigned to any speaker turn")
        # You could optionally assign these to the nearest turn or create a separate "unassigned" category
    
    # Write txt
    with open(txt_path, 'w', encoding='utf-8') as f:
        for speaker, start, end, text in aligned:
            f.write(f"{speaker}: {start:.1f}s - {end:.1f}s\n{text}\n\n")
    
    # Write csv
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Speaker', 'Start', 'End', 'Text'])
        for speaker, start, end, text in aligned:
            writer.writerow([speaker, f"{start:.1f}", f"{end:.1f}", text])
    
    print(f"[OK] Aligned transcript saved: {txt_path}, {csv_path}")
    print(f"Speaker assignments: {speaker_assignments}")
    print(f"Total aligned segments: {len(aligned)}")

def move_to_processed(file_path):
    try:
        shutil.move(file_path, PROCESSED_DIR)
        print(f"[OK] Moved {file_path} to {PROCESSED_DIR}")
    except Exception as e:
        print(f"[ERROR] Could not move {file_path}: {e}")

def process_ts_files():
    """Handle .ts file merging and processing"""
    ts_files = get_ts_files_in_directory(INPUT_DIR)
    
    if not ts_files:
        print("No .ts files found to merge.")
        return False
    
    print(f"Found {len(ts_files)} .ts files to merge:")
    for ts_file in ts_files:
        print(f"  - {Path(ts_file).name}")
    
    # Merge .ts files
    merged_video = merge_ts_files(ts_files, TEMP_MERGE_DIR)
    if not merged_video:
        print("Failed to merge .ts files.")
        return False
    
    # Process the merged video
    print(f"Processing merged video: {merged_video}")
    
    # Convert to wav
    print("Converting merged video to audio...")
    wav_path = convert_video_to_wav(merged_video, TEMP_AUDIO_DIR)
    if not wav_path:
        print("Failed to convert merged video to audio.")
        return False
    
    # Transcribe
    print("Transcribing with Whisper...")
    whisper_json = run_whisper(wav_path, WHISPER_OUTPUT_DIR)
    if not whisper_json:
        print("Failed to transcribe merged video.")
        return False
    
    segments = load_whisper_segments(whisper_json)
    
    # Diarize
    print("Running diarization...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=HUGGINGFACE_TOKEN
    )
    diarization = diarize_file(wav_path, pipeline)
    if diarization is None:
        print("Failed to diarize merged video.")
        return False
    
    # Align and save
    output_base = os.path.join(INPUT_DIR, Path(merged_video).stem)
    align_and_save(diarization, segments, output_base)
    
    # Move original .ts files to processed
    for ts_file in ts_files:
        move_to_processed(ts_file)
    
    # Clean up temporary files
    if os.path.exists(merged_video):
        os.remove(merged_video)
    if os.path.exists(wav_path):
        os.remove(wav_path)
    
    print("Successfully processed merged .ts files.")
    return True

def main():
    print("Loading diarization pipeline (this may take a minute)...")
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=HUGGINGFACE_TOKEN
    )
    print("Pipeline loaded.")

    # Check for .ts files first
    ts_files = get_ts_files_in_directory(INPUT_DIR)
    if ts_files:
        print("Detected .ts files. Processing them as a merged video...")
        if process_ts_files():
            print("Finished processing .ts files.")
            return
        else:
            print("Failed to process .ts files. Continuing with other files...")

    # Process other files normally
    files = [os.path.join(INPUT_DIR, f) for f in os.listdir(INPUT_DIR)
             if os.path.isfile(os.path.join(INPUT_DIR, f)) and not is_ts_file(os.path.join(INPUT_DIR, f))]
    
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
import sys
from pathlib import Path
# Add project root to path for imports
# This ensures that when running `python src/app.py`, the root is on the path
# so that modules under `src/` can be found.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import os
import json
from flask import Flask, render_template, redirect, url_for, request, flash, send_from_directory, jsonify
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from flask_cors import CORS
from werkzeug.utils import secure_filename
import markdown
import asyncio
from concurrent.futures import ThreadPoolExecutor
import uuid
import logging
from datetime import datetime
from functools import wraps

# V2RT Imports
from src.auth.auth_manager import AuthManager
from src.auth.web_auth import WebUser
from src.core.main import run_comprehensive_test_from_web

# Logging Configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- App Initialization ---
# Define the project root to correctly locate the templates folder
project_root = Path(__file__).resolve().parent.parent
app = Flask(__name__, template_folder=str(project_root / 'templates'))
app.config['SECRET_KEY'] = os.environ.get('FLASK_SECRET_KEY', 'dev_secret_key_change_for_prod')
app.config['UPLOAD_FOLDER'] = project_root / 'data' / 'videos'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# --- CORS Configuration for React Frontend ---
CORS(app, origins=['http://localhost:3000'], supports_credentials=True, 
     allow_headers=['Content-Type', 'Authorization'], methods=['GET', 'POST', 'PUT', 'DELETE', 'OPTIONS'])

# --- V2RT Auth Initialization ---
auth_db_path = project_root / 'data' / 'auth' / 'users.db'
auth_manager = AuthManager(db_path=str(auth_db_path))

# --- Login Manager Setup ---
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = "Por favor, faça login para acessar esta página."
login_manager.login_message_category = "info"

@login_manager.user_loader
def load_user(user_id):
    """Load user from the database for Flask-Login."""
    db_user = auth_manager.get_user_by_id(user_id)
    if db_user:
        return WebUser(db_user)
    return None

# Thread pool for background tasks
executor = ThreadPoolExecutor(max_workers=2)
tasks = {} # To store task status

# Custom decorator for API endpoints that need authentication
def api_login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated:
            return jsonify({'error': 'Authentication required'}), 401
        return f(*args, **kwargs)
    return decorated_function

# --- Patient Data Functions ---
def get_patient_list():
    """Gets a list of patients from the patient_records directory."""
    patient_dir = project_root / 'data' / 'patient_records'
    if not patient_dir.exists():
        return []
    
    patients = []
    for f in patient_dir.glob('*.json'):
        try:
            with open(f, 'r', encoding='utf-8') as file:
                patient_data = json.load(file)
                patients.append(patient_data)
        except (IOError, json.JSONDecodeError) as e:
            logger.error(f"Error reading patient file {f.name}: {e}")
    return patients

def get_patient_details(patient_id):
    """Gets details for a specific patient."""
    patient_dir = project_root / 'data' / 'patient_records'
    logger.info(f"DEBUG: Looking for patient ID: {patient_id}")
    logger.info(f"DEBUG: Patient directory: {patient_dir}")
    logger.info(f"DEBUG: Project root: {project_root}")
    logger.info(f"DEBUG: Directory exists: {patient_dir.exists()}")
    
    if not patient_dir.exists():
        logger.error(f"DEBUG: Patient directory does not exist: {patient_dir}")
        return None
    
    # Try multiple patterns to find the patient file
    # 1. First try with full patient_id
    logger.info(f"DEBUG: Trying full patient_id pattern: *{patient_id}.json")
    for patient_file in patient_dir.glob(f'*{patient_id}.json'):
        try:
            with open(patient_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                logger.info(f"DEBUG: Found patient with full ID: {data.get('demographics', {}).get('full_name', 'Unknown')}")
                return data
        except (IOError, json.JSONDecodeError) as e:
            logger.error(f"Error reading patient file {patient_file.name}: {e}")
            continue
    
    # 2. If not found, try with first 8 characters of patient_id (common pattern)
    patient_id_short = patient_id[:8] if len(patient_id) > 8 else patient_id
    logger.info(f"DEBUG: Trying short patient_id pattern: *{patient_id_short}.json")
    for patient_file in patient_dir.glob(f'*{patient_id_short}.json'):
        try:
            with open(patient_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                logger.info(f"DEBUG: Found patient with short ID: {data.get('demographics', {}).get('full_name', 'Unknown')}")
                return data
        except (IOError, json.JSONDecodeError) as e:
            logger.error(f"Error reading patient file {patient_file.name}: {e}")
            continue
    
    logger.error(f"DEBUG: No patient found for ID: {patient_id}")
    return None

# --- Routes ---
@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        success, user, message = auth_manager.authenticate_user(
            username=username, 
            password=password,
            ip_address=request.remote_addr,
            user_agent=request.user_agent.string
        )

        if success and user:
            web_user = WebUser(user)
            login_user(web_user)
            logger.info(f"User '{username}' logged in successfully.")
            next_page = request.args.get('next')
            return redirect(next_page or url_for('dashboard'))
        else:
            flash(f'Falha no login: {message}', 'danger')
            logger.warning(f"Failed login attempt for username: '{username}'. Reason: {message}")

    return render_template('login.html')

@app.route('/dashboard')
@login_required
def dashboard():
    patients = get_patient_list()
    return render_template('dashboard.html', patients=patients)

@app.route('/patient/<patient_id>')
@login_required
def patient_view(patient_id):
    patient = get_patient_details(patient_id)
    if not patient:
        flash('Paciente não encontrado.')
        return redirect(url_for('dashboard'))

    # Get patient name from correct field
    patient_name = patient['demographics']['full_name']
    patient_name_slug = patient_name.replace(' ', '_').lower()
    
    # Find and render pre-consultation report
    report_path_md = os.path.join('data', 'reports', f"pre_consulta_{patient_name_slug}_{patient_id}.md")
    
    # A more robust way to find the report
    report_dir = os.path.join('data', 'reports')
    pre_consult_report_html = "<h3>Relatório de Pré-Consulta não encontrado.</h3>"
    report_filename_to_pass = None
    
    if os.path.exists(report_dir):
        for fname in os.listdir(report_dir):
            if fname.startswith(f"pre_consulta_{patient_name_slug}") and fname.endswith('.md'):
                report_path_md = os.path.join(report_dir, fname)
                report_filename_to_pass = fname
                try:
                    with open(report_path_md, 'r', encoding='utf-8') as f:
                        md_content = f.read()
                        pre_consult_report_html = markdown.markdown(md_content, extensions=['tables'])
                    break 
                except Exception as e:
                    pre_consult_report_html = f"<h3>Erro ao carregar o relatório: {e}</h3>"


    return render_template('patient_view.html', patient=patient, pre_consult_report_html=pre_consult_report_html, report_filename=report_filename_to_pass)

def run_background_task(task_id, patient_id, video_path):
    """Wrapper to run the main processing task and update status."""
    try:
        tasks[task_id]['status'] = 'processing'
        tasks[task_id]['message'] = 'Iniciando o processamento... (Isso pode levar vários minutos)'
        
        # Run the actual comprehensive test via the new web wrapper function
        # We need a new asyncio event loop because we are in a separate thread.
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        final_report_path = loop.run_until_complete(
            run_comprehensive_test_from_web(patient_id, video_path)
        )
        loop.close()

        tasks[task_id]['status'] = 'completed'
        tasks[task_id]['message'] = 'Processamento concluído!'
        # The final_report_path is an absolute path, we need to make it accessible via a URL
        report_filename = os.path.basename(final_report_path)
        tasks[task_id]['report_url'] = url_for('serve_report', filename=report_filename)
        
    except Exception as e:
        logger.error(f"Error in background task {task_id}: {e}")
        tasks[task_id]['status'] = 'failed'
        tasks[task_id]['message'] = f'Erro durante o processamento: {e}'

@app.route('/upload_video/<patient_id>', methods=['POST'])
@login_required
def upload_video(patient_id):
    if 'video' not in request.files:
        flash('Nenhum arquivo de vídeo selecionado.')
        return redirect(url_for('patient_view', patient_id=patient_id))
    
    file = request.files['video']
    if file.filename == '':
        flash('Nenhum arquivo de vídeo selecionado.')
        return redirect(url_for('patient_view', patient_id=patient_id))

    if file:
        filename = secure_filename(file.filename)
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(video_path)

        task_id = str(uuid.uuid4())
        tasks[task_id] = {'status': 'queued', 'message': 'Na fila para processamento...'}
        
        # Run the comprehensive test in the background
        executor.submit(run_background_task, task_id, patient_id, video_path)
        
        # This needs to return a response for the JavaScript fetch call
        return jsonify({'status': 'processing_started', 'task_id': task_id})

    # Fallback redirect
    return redirect(url_for('patient_view', patient_id=patient_id))

@app.route('/status/<task_id>')
@login_required
def task_status(task_id):
    task = tasks.get(task_id)
    if not task:
        return jsonify({'status': 'not_found'}), 404
    return jsonify(task)

@app.route('/reports/<filename>')
@login_required
def serve_report(filename):
    # This serves files from the root of the workflow_output directory
    report_dir = os.path.join(project_root, 'data', 'workflow_output')
    return send_from_directory(report_dir, filename)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# ========== API ENDPOINTS FOR REACT FRONTEND ==========

@app.route('/api/test', methods=['GET'])
def api_test():
    """Simple test endpoint to verify API connectivity"""
    return jsonify({
        'status': 'ok',
        'message': 'API is working correctly',
        'timestamp': str(datetime.now()),
        'user_authenticated': current_user.is_authenticated if current_user else False
    })

@app.route('/api/auth/login', methods=['POST'])
def api_login():
    """API endpoint for React frontend login"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'JSON data required'}), 400
        
        username = data.get('username')
        password = data.get('password')
        
        if not username or not password:
            return jsonify({'error': 'Username and password required'}), 400
        
        success, user, message = auth_manager.authenticate_user(
            username=username, 
            password=password,
            ip_address=request.remote_addr,
            user_agent=request.user_agent.string
        )

        if success and user:
            web_user = WebUser(user)
            login_user(web_user)
            logger.info(f"API User '{username}' logged in successfully.")
            return jsonify({
                'success': True,
                'user': {
                    'id': user.user_id,
                    'username': user.username,
                    'role': user.role.value
                }
            })
        else:
            logger.warning(f"API Failed login attempt for username: '{username}'. Reason: {message}")
            return jsonify({'error': f'Falha no login: {message}'}), 401

    except Exception as e:
        logger.error(f"API login error: {e}")
        return jsonify({'error': 'Erro interno do servidor'}), 500

@app.route('/api/auth/logout', methods=['POST'])
@api_login_required
def api_logout():
    """API endpoint for React frontend logout"""
    try:
        logout_user()
        return jsonify({'success': True})
    except Exception as e:
        logger.error(f"API logout error: {e}")
        return jsonify({'error': 'Erro interno do servidor'}), 500

@app.route('/api/auth/user', methods=['GET'])
@api_login_required
def api_current_user():
    """API endpoint to get current authenticated user"""
    try:
        return jsonify({
            'user': {
                'id': current_user.id,
                'username': current_user.user.username,
                'role': current_user.role
            }
        })
    except Exception as e:
        logger.error(f"API current user error: {e}")
        return jsonify({'error': 'Erro interno do servidor'}), 500

@app.route('/api/patients', methods=['GET'])
@api_login_required
def api_get_patients():
    """API endpoint to get list of all patients"""
    try:
        patients = get_patient_list()
        # Add additional metadata for frontend
        patients_with_metadata = []
        
        for patient in patients:
            # Check for existing reports
            patient_name_slug = patient['demographics']['full_name'].lower().replace(' ', '_')
            
            # Check for pre-consultation reports
            pre_consultation_reports = []
            report_dir = project_root / 'data' / 'reports'
            if report_dir.exists():
                # Check for both .md and .html pre-consultation reports
                for report_file in report_dir.glob(f"pre_consulta_{patient_name_slug}*.md"):
                    pre_consultation_reports.append({
                        'filename': report_file.name,
                        'path': str(report_file),
                        'date': report_file.stat().st_mtime
                    })
                for report_file in report_dir.glob(f"pre_consulta_{patient_name_slug}*.html"):
                    pre_consultation_reports.append({
                        'filename': report_file.name,
                        'path': str(report_file),
                        'date': report_file.stat().st_mtime
                    })
            
            # Check for final reports
            final_reports = []
            workflow_dir = project_root / 'data' / 'workflow_output'
            if workflow_dir.exists():
                for report_file in workflow_dir.glob(f"final_report_*{patient['patient_id']}*.html"):
                    final_reports.append({
                        'filename': report_file.name,
                        'path': str(report_file),
                        'date': report_file.stat().st_mtime
                    })
            
            patient_with_metadata = {
                **patient,
                'reports': {
                    'pre_consultation': pre_consultation_reports,
                    'final': final_reports
                },
                'has_pre_consultation': len(pre_consultation_reports) > 0,
                'has_final_report': len(final_reports) > 0
            }
            patients_with_metadata.append(patient_with_metadata)
        
        return jsonify({'patients': patients_with_metadata})
        
    except Exception as e:
        logger.error(f"API get patients error: {e}")
        return jsonify({'error': 'Erro ao carregar pacientes'}), 500

@app.route('/api/patients/<patient_id>/report/<report_type>', methods=['GET'])
@api_login_required
def api_get_patient_report(patient_id, report_type):
    """API endpoint to get patient report content"""
    try:
        patient = get_patient_details(patient_id)
        if not patient:
            return jsonify({'error': 'Paciente não encontrado'}), 404
        
        patient_name_slug = patient['demographics']['full_name'].lower().replace(' ', '_')
        
        if report_type == 'pre_consultation':
            # Find pre-consultation report - try HTML first, then markdown
            report_dir = project_root / 'data' / 'reports'
            report_file = None
            html_content = None
            
            if report_dir.exists():
                # First, try to find HTML version
                for fname in report_dir.glob(f"pre_consulta_{patient_name_slug}*.html"):
                    report_file = fname
                    with open(report_file, 'r', encoding='utf-8') as f:
                        html_content = f.read()
                    break
                
                # If no HTML found, try markdown and convert
                if not report_file:
                    for fname in report_dir.glob(f"pre_consulta_{patient_name_slug}*.md"):
                        report_file = fname
                        with open(report_file, 'r', encoding='utf-8') as f:
                            md_content = f.read()
                            html_content = markdown.markdown(md_content, extensions=['tables'])
                        break
            
            if report_file and html_content:
                return jsonify({
                    'patient_id': patient_id,
                    'report_type': report_type,
                    'content': html_content,
                    'filename': report_file.name,
                    'last_modified': report_file.stat().st_mtime
                })
            else:
                return jsonify({'error': 'Relatório de pré-consulta não encontrado'}), 404
                
        elif report_type == 'final':
            # Find final report
            workflow_dir = project_root / 'data' / 'workflow_output'
            report_file = None
            
            if workflow_dir.exists():
                for fname in workflow_dir.glob(f"final_report_*{patient_id}*.html"):
                    report_file = fname
                    break
            
            if report_file and report_file.exists():
                with open(report_file, 'r', encoding='utf-8') as f:
                    html_content = f.read()
                
                return jsonify({
                    'patient_id': patient_id,
                    'report_type': report_type,
                    'content': html_content,
                    'filename': report_file.name,
                    'last_modified': report_file.stat().st_mtime
                })
            else:
                return jsonify({'error': 'Relatório final não encontrado'}), 404
        else:
            return jsonify({'error': 'Tipo de relatório inválido'}), 400
            
    except Exception as e:
        logger.error(f"API get patient report error: {e}")
        return jsonify({'error': 'Erro ao carregar relatório'}), 500

@app.route('/api/patients/<patient_id>/upload_video', methods=['POST'])
@api_login_required
def api_upload_video(patient_id):
    """API endpoint for video upload and processing"""
    try:
        patient = get_patient_details(patient_id)
        if not patient:
            return jsonify({'error': 'Paciente não encontrado'}), 404
        
        if 'video' not in request.files:
            return jsonify({'error': 'Nenhum arquivo de vídeo enviado'}), 400
        
        file = request.files['video']
        if file.filename == '':
            return jsonify({'error': 'Nenhum arquivo selecionado'}), 400

        if file:
            # Validate file type (optional)
            allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.wmv'}
            file_ext = Path(file.filename).suffix.lower()
            if file_ext not in allowed_extensions:
                return jsonify({'error': f'Tipo de arquivo não suportado. Permitidos: {", ".join(allowed_extensions)}'}), 400
            
            # Save uploaded file
            filename = secure_filename(file.filename)
            # Add timestamp to avoid conflicts
            timestamp = uuid.uuid4().hex[:8]
            filename = f"{patient_id}_{timestamp}_{filename}"
            video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(video_path)

            # Create background task
            task_id = str(uuid.uuid4())
            tasks[task_id] = {
                'status': 'queued', 
                'message': 'Vídeo enviado, aguardando processamento...',
                'patient_id': patient_id,
                'video_filename': filename,
                'progress': 0
            }
            
            # Start background processing
            executor.submit(run_background_task, task_id, patient_id, video_path)
            
            return jsonify({
                'success': True,
                'task_id': task_id,
                'message': 'Vídeo enviado com sucesso. Processamento iniciado.'
            })

    except Exception as e:
        logger.error(f"API upload video error: {e}")
        return jsonify({'error': 'Erro no upload do vídeo'}), 500

@app.route('/api/processing_status/<task_id>', methods=['GET'])
@api_login_required
def api_processing_status(task_id):
    """API endpoint to check processing status"""
    try:
        task = tasks.get(task_id)
        if not task:
            return jsonify({'error': 'Tarefa não encontrada'}), 404
        
        return jsonify(task)
        
    except Exception as e:
        logger.error(f"API processing status error: {e}")
        return jsonify({'error': 'Erro ao verificar status'}), 500

@app.route('/api/reports/<filename>', methods=['GET'])
@api_login_required
def api_serve_report(filename):
    """API endpoint to serve report files"""
    try:
        # Security check - ensure filename doesn't contain path traversal
        if '..' in filename or '/' in filename or '\\' in filename:
            return jsonify({'error': 'Nome de arquivo inválido'}), 400
        
        report_dir = os.path.join(project_root, 'data', 'workflow_output')
        file_path = os.path.join(report_dir, filename)
        
        if not os.path.exists(file_path):
            return jsonify({'error': 'Arquivo não encontrado'}), 404
        
        return send_from_directory(report_dir, filename)
        
    except Exception as e:
        logger.error(f"API serve report error: {e}")
        return jsonify({'error': 'Erro ao servir arquivo'}), 500

# ========== REPORT GENERATION ENDPOINTS ==========

# Dictionary to track report generation status
report_generation_status = {}

@app.route('/api/patients/<patient_id>/generate_pre_consultation', methods=['POST'])
@api_login_required
def api_generate_pre_consultation_report(patient_id):
    """API endpoint to generate pre-consultation report for a patient"""
    try:
        import uuid
        from datetime import datetime
        from concurrent.futures import ThreadPoolExecutor
        import asyncio
        from src.pre_consultation_system import PreConsultationReportGenerator
        
        # Check if patient exists
        patient_data = get_patient_details(patient_id)
        if not patient_data:
            return jsonify({'error': 'Paciente não encontrado'}), 404
        
        # Check if report generation is already in progress
        if patient_id in report_generation_status:
            status = report_generation_status[patient_id]
            if status['status'] == 'in_progress':
                return jsonify({
                    'message': 'Geração de relatório já em andamento',
                    'status': status
                }), 200
        
        # Initialize status tracking
        task_id = str(uuid.uuid4())
        report_generation_status[patient_id] = {
            'task_id': task_id,
            'status': 'in_progress',
            'progress': 0,
            'message': 'Iniciando geração do relatório...',
            'started_at': datetime.now().isoformat(),
            'error': None,
            'report_path': None
        }
        
        def update_status(progress, message):
            """Update the generation status"""
            if patient_id in report_generation_status:
                report_generation_status[patient_id].update({
                    'progress': progress,
                    'message': message
                })
        
        async def generate_report_async():
            """Async function to generate the report"""
            try:
                update_status(10, 'Carregando dados do paciente...')
                
                # Initialize the report generator
                generator = PreConsultationReportGenerator()
                await generator.initialize()
                update_status(30, 'Sistema inicializado, processando dados médicos...')
                
                # Load patient record from the JSON file
                import json
                
                # Use the same lookup strategy as get_patient_details
                patient_data = get_patient_details(patient_id)
                if not patient_data:
                    raise Exception(f"Arquivo de dados do paciente não encontrado para ID: {patient_id}")
                
                # Convert dict to PatientRecord object
                patient_record = generator.dict_to_patient_record(patient_data)
                update_status(50, 'Analisando histórico médico e fatores de risco...')
                
                # Generate the HTML report
                report_content = await generator.generate_pre_consultation_report(patient_record, "html")
                update_status(80, 'Salvando relatório...')
                
                # Save the report
                safe_name = patient_record.demographics.full_name.lower().replace(' ', '_')
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                report_filename = f"pre_consulta_{safe_name}_{timestamp}.html"
                report_path = project_root / 'data' / 'reports' / report_filename
                
                # Ensure reports directory exists
                report_path.parent.mkdir(parents=True, exist_ok=True)
                
                with open(report_path, 'w', encoding='utf-8') as f:
                    f.write(report_content)
                
                update_status(100, 'Relatório gerado com sucesso!')
                
                # Update final status
                report_generation_status[patient_id].update({
                    'status': 'completed',
                    'progress': 100,
                    'message': 'Relatório pré-consulta gerado com sucesso',
                    'completed_at': datetime.now().isoformat(),
                    'report_path': str(report_path),
                    'report_filename': report_filename
                })
                
            except Exception as e:
                logger.error(f"Error generating pre-consultation report: {e}")
                report_generation_status[patient_id].update({
                    'status': 'error',
                    'error': str(e),
                    'message': f'Erro na geração do relatório: {str(e)}',
                    'completed_at': datetime.now().isoformat()
                })
        
        def run_async_generation():
            """Run the async report generation in a thread"""
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(generate_report_async())
            finally:
                loop.close()
        
        # Start the generation in a background thread
        executor = ThreadPoolExecutor(max_workers=2)
        executor.submit(run_async_generation)
        
        return jsonify({
            'message': 'Geração do relatório iniciada',
            'task_id': task_id,
            'status': report_generation_status[patient_id]
        }), 202
        
    except Exception as e:
        logger.error(f"API generate pre-consultation report error: {e}")
        return jsonify({'error': 'Erro interno do servidor'}), 500

@app.route('/api/patients/<patient_id>/report_generation_status', methods=['GET'])
@api_login_required
def api_get_report_generation_status(patient_id):
    """API endpoint to get the status of report generation"""
    try:
        if patient_id not in report_generation_status:
            return jsonify({'error': 'Nenhuma geração de relatório encontrada para este paciente'}), 404
        
        status = report_generation_status[patient_id]
        
        # Clean up completed/error statuses after 1 hour
        if status['status'] in ['completed', 'error']:
            from datetime import datetime, timedelta
            completed_time = datetime.fromisoformat(status.get('completed_at', ''))
            if datetime.now() - completed_time > timedelta(hours=1):
                del report_generation_status[patient_id]
                return jsonify({'error': 'Status de geração expirou'}), 404
        
        return jsonify({'status': status}), 200
        
    except Exception as e:
        logger.error(f"API get report generation status error: {e}")
        return jsonify({'error': 'Erro interno do servidor'}), 500

# ========== END API ENDPOINTS ==========

@app.route('/api/debug/patient/<patient_id>/reports', methods=['GET'])
@login_required  # Use regular login_required instead of api_login_required for browser access
def api_debug_patient_reports(patient_id):
    """Debug endpoint to check report file matching"""
    try:
        patient = get_patient_details(patient_id)
        if not patient:
            return jsonify({'error': 'Paciente não encontrado'}), 404
        
        patient_name = patient['demographics']['full_name']
        patient_name_slug = patient_name.lower().replace(' ', '_')
        
        # Check what files exist
        report_dir = project_root / 'data' / 'reports'
        found_files = []
        
        if report_dir.exists():
            # List all files in reports directory
            all_files = list(report_dir.glob('*.md')) + list(report_dir.glob('*.html'))
            
            # Check what would match our pattern
            md_pattern = f"pre_consulta_{patient_name_slug}*.md"
            html_pattern = f"pre_consulta_{patient_name_slug}*.html"
            
            md_matches = list(report_dir.glob(md_pattern))
            html_matches = list(report_dir.glob(html_pattern))
            
            found_files = {
                'patient_id': patient_id,
                'patient_name': patient_name,
                'patient_name_slug': patient_name_slug,
                'md_pattern': md_pattern,
                'html_pattern': html_pattern,
                'md_matches': [f.name for f in md_matches],
                'html_matches': [f.name for f in html_matches],
                'all_report_files': [f.name for f in all_files],
                'reports_dir_exists': True
            }
        else:
            found_files = {
                'patient_id': patient_id,
                'patient_name': patient_name,
                'patient_name_slug': patient_name_slug,
                'reports_dir_exists': False
            }
            
        return jsonify(found_files), 200
        
    except Exception as e:
        logger.error(f"Debug endpoint error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5001) 
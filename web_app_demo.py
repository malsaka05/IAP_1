#!/usr/bin/env python3
"""
V2RT 0.2 Web Application Demo
Demonstração de Integração de Autenticação Web

Example Flask web application demonstrating the authentication
system integration with login, logout, role-based access control,
and secure session management.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
from werkzeug.security import generate_password_hash
import os
import logging
from datetime import timedelta

# Import our authentication system
from auth import AuthManager, SessionManager, WebAuthMiddleware
from auth import login_required, admin_required, require_auth, api_auth_required
from auth.session_manager import create_session_manager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)

# Configuration
app.config.update(
    SECRET_KEY=os.environ.get('SECRET_KEY', 'dev-key-change-in-production'),
    SESSION_COOKIE_SECURE=False,  # Set to True for HTTPS in production
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    PERMANENT_SESSION_LIFETIME=timedelta(hours=8)
)

# Initialize authentication system
auth_manager = AuthManager(
    db_path="./data/auth/users.db",
    master_password="demo-master-password"  # Change in production
)

session_manager = create_session_manager(auth_manager, app.config)
web_auth = WebAuthMiddleware(session_manager)

# Initialize with app
web_auth.init_app(app)

# Inject session manager into request context
@app.before_request
def inject_session_manager():
    request.session_manager = session_manager

# Routes

@app.route('/')
def index():
    """Home page"""
    current_user = session_manager.get_current_user()
    session_info = session_manager.get_session_info() if current_user else {}
    
    return render_template('demo_index.html', 
                         current_user=current_user,
                         session_info=session_info)

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page"""
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        remember_me = bool(request.form.get('remember_me'))
        
        if not username or not password:
            flash('Por favor, preencha todos os campos.', 'error')
            return render_template('demo_login.html')
        
        # Authenticate user
        success, user, message = auth_manager.authenticate_user(
            username=username,
            password=password,
            ip_address=request.remote_addr,
            user_agent=request.headers.get('User-Agent')
        )
        
        if success:
            # Create session
            try:
                session_token, session_info = session_manager.login_user(user, remember_me)
                flash(f'Bem-vindo, {user.full_name}!', 'success')
                
                # Redirect to next page or dashboard
                next_page = request.args.get('next')
                return redirect(next_page) if next_page else redirect(url_for('dashboard'))
                
            except Exception as e:
                logger.error(f"Error creating session: {e}")
                flash('Erro ao criar sessão. Tente novamente.', 'error')
        else:
            flash(message, 'error')
    
    return render_template('demo_login.html')

@app.route('/logout')
def logout():
    """Logout"""
    session_manager.logout_user()
    flash('Logout realizado com sucesso.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    """User dashboard - requires authentication"""
    current_user = session_manager.get_current_user()
    session_info = session_manager.get_session_info()
    
    return render_template('demo_dashboard.html',
                         current_user=current_user,
                         session_info=session_info)

@app.route('/admin')
@admin_required
def admin_panel():
    """Admin panel - requires admin role"""
    users = auth_manager.list_users()
    return render_template('demo_admin.html', users=users)

@app.route('/psychiatrist')
@require_auth(['psychiatrist', 'admin'])
def psychiatrist_area():
    """Psychiatrist area - requires psychiatrist role or admin"""
    return render_template('demo_psychiatrist.html')

@app.route('/technician')
@require_auth(['technician', 'psychiatrist', 'admin'])
def technician_area():
    """Technician area - requires technician role or higher"""
    return render_template('demo_technician.html')

# API Routes

@app.route('/api/session')
@api_auth_required
def api_session_info():
    """API endpoint to get session information"""
    session_info = session_manager.get_session_info()
    return jsonify({
        'status': 'success',
        'session': session_info
    })

@app.route('/api/users')
@require_auth(['admin'])
def api_list_users():
    """API endpoint to list users - admin only"""
    try:
        users = auth_manager.list_users()
        user_list = []
        
        for user in users:
            user_list.append({
                'username': user.username,
                'full_name': user.full_name,
                'role': user.role.value,
                'email': user.email,
                'is_active': user.is_active,
                'last_login': user.last_login.isoformat() if user.last_login else None
            })
        
        return jsonify({
            'status': 'success',
            'users': user_list,
            'total': len(user_list)
        })
        
    except Exception as e:
        logger.error(f"Error listing users: {e}")
        return jsonify({
            'status': 'error',
            'message': 'Erro ao listar usuários'
        }), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'service': 'V2RT Authentication Demo',
        'timestamp': str(session_manager.session_timeout)
    })

# Create basic templates if they don't exist
def create_demo_templates():
    """Create basic demo templates"""
    templates_dir = Path('templates')
    templates_dir.mkdir(exist_ok=True)
    
    # Base template
    base_template = '''<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{% block title %}V2RT Authentication Demo{% endblock %}</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }
        .container { max-width: 800px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .header { border-bottom: 1px solid #eee; padding-bottom: 20px; margin-bottom: 20px; }
        .nav { margin-bottom: 20px; }
        .nav a { margin-right: 15px; padding: 8px 16px; text-decoration: none; background: #007bff; color: white; border-radius: 4px; }
        .nav a:hover { background: #0056b3; }
        .flash { padding: 10px; margin: 10px 0; border-radius: 4px; }
        .flash.success { background: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
        .flash.error { background: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
        .flash.info { background: #d1ecf1; color: #0c5460; border: 1px solid #bee5eb; }
        .form-group { margin-bottom: 15px; }
        .form-group label { display: block; margin-bottom: 5px; font-weight: bold; }
        .form-group input { width: 100%; padding: 8px; border: 1px solid #ddd; border-radius: 4px; }
        .btn { padding: 10px 20px; background: #007bff; color: white; border: none; border-radius: 4px; cursor: pointer; }
        .btn:hover { background: #0056b3; }
        .user-info { background: #f8f9fa; padding: 15px; border-radius: 4px; margin-bottom: 20px; }
        .role-badge { padding: 4px 8px; background: #6c757d; color: white; border-radius: 12px; font-size: 12px; }
        .role-admin { background: #dc3545; }
        .role-psychiatrist { background: #28a745; }
        .role-technician { background: #17a2b8; }
        .role-viewer { background: #6c757d; }
        .role-auditor { background: #ffc107; color: black; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔐 V2RT Authentication Demo</h1>
            <p>Sistema de Demonstração de Autenticação para Psiquiatria Forense</p>
        </div>
        
        <div class="nav">
            <a href="{{ url_for('index') }}">Início</a>
            {% if current_user %}
                <a href="{{ url_for('dashboard') }}">Dashboard</a>
                {% if current_user.role.value == 'admin' %}
                    <a href="{{ url_for('admin_panel') }}">Admin</a>
                {% endif %}
                {% if current_user.role.value in ['psychiatrist', 'admin'] %}
                    <a href="{{ url_for('psychiatrist_area') }}">Psiquiatra</a>
                {% endif %}
                {% if current_user.role.value in ['technician', 'psychiatrist', 'admin'] %}
                    <a href="{{ url_for('technician_area') }}">Técnico</a>
                {% endif %}
                <a href="{{ url_for('logout') }}">Logout</a>
            {% else %}
                <a href="{{ url_for('login') }}">Login</a>
            {% endif %}
        </div>
        
        {% with messages = get_flashed_messages(with_categories=true) %}
            {% if messages %}
                {% for category, message in messages %}
                    <div class="flash {{ category }}">{{ message }}</div>
                {% endfor %}
            {% endif %}
        {% endwith %}
        
        {% block content %}{% endblock %}
    </div>
</body>
</html>'''
    
    # Index template
    index_template = '''{% extends "demo_base.html" %}
{% block content %}
<h2>Bem-vindo ao Sistema V2RT</h2>

{% if current_user %}
    <div class="user-info">
        <h3>👤 Usuário Autenticado</h3>
        <p><strong>Nome:</strong> {{ current_user.full_name }}</p>
        <p><strong>Usuário:</strong> {{ current_user.username }}</p>
        <p><strong>Função:</strong> <span class="role-badge role-{{ current_user.role.value }}">{{ current_user.role.value }}</span></p>
        <p><strong>Departamento:</strong> {{ current_user.department or 'Não especificado' }}</p>
        {% if session_info %}
            <p><strong>Tempo de sessão:</strong> {{ session_info.session_duration or 'N/A' }}</p>
            <p><strong>Expira em:</strong> {{ session_info.expires_in or 'N/A' }}</p>
        {% endif %}
    </div>
    
    <p>Você está autenticado e pode acessar as áreas restritas do sistema.</p>
    <a href="{{ url_for('dashboard') }}" class="btn">Ir para Dashboard</a>
{% else %}
    <p>Este é um sistema de demonstração do módulo de autenticação V2RT para psiquiatria forense.</p>
    <p>Faça login para acessar as funcionalidades protegidas.</p>
    <a href="{{ url_for('login') }}" class="btn">Fazer Login</a>
{% endif %}

<h3>📋 Funcionalidades</h3>
<ul>
    <li>🔐 Autenticação segura com bcrypt</li>
    <li>🎭 Controle de acesso baseado em funções</li>
    <li>📊 Auditoria e logs de segurança</li>
    <li>🔒 Criptografia de dados sensíveis</li>
    <li>⚖️ Compliance com LGPD</li>
    <li>🧠 Integração com sistema de psiquiatria forense</li>
</ul>
{% endblock %}'''
    
    # Login template
    login_template = '''{% extends "demo_base.html" %}
{% block content %}
<h2>🔐 Login</h2>

<form method="POST">
    <div class="form-group">
        <label for="username">Nome de usuário ou email:</label>
        <input type="text" id="username" name="username" required>
    </div>
    
    <div class="form-group">
        <label for="password">Senha:</label>
        <input type="password" id="password" name="password" required>
    </div>
    
    <div class="form-group">
        <label>
            <input type="checkbox" name="remember_me"> Lembrar por 30 dias
        </label>
    </div>
    
    <button type="submit" class="btn">Entrar</button>
</form>

<div style="margin-top: 30px; padding: 15px; background: #e9ecef; border-radius: 4px;">
    <h4>👤 Usuários de Demo</h4>
    <p>Use o admin tool para criar usuários de teste:</p>
    <code>python admin_auth.py --create-user</code>
</div>
{% endblock %}'''
    
    # Dashboard template
    dashboard_template = '''{% extends "demo_base.html" %}
{% block content %}
<h2>📊 Dashboard</h2>

<div class="user-info">
    <h3>Informações da Sessão</h3>
    <p><strong>Usuário:</strong> {{ current_user.full_name }}</p>
    <p><strong>Função:</strong> <span class="role-badge role-{{ current_user.role.value }}">{{ current_user.role.value }}</span></p>
    <p><strong>Email:</strong> {{ current_user.email }}</p>
    {% if session_info %}
        <p><strong>Login em:</strong> {{ session_info.login_time }}</p>
        <p><strong>Tempo de sessão:</strong> {{ session_info.session_duration }}</p>
        <p><strong>Expira em:</strong> {{ session_info.expires_in }}</p>
        <p><strong>IP:</strong> {{ session_info.ip_address }}</p>
    {% endif %}
</div>

<h3>🔐 Áreas Protegidas</h3>
<p>Acesso baseado na sua função:</p>

<div style="margin: 20px 0;">
    {% if current_user.role.value == 'admin' %}
        <a href="{{ url_for('admin_panel') }}" class="btn">🛠️ Painel Administrativo</a>
    {% endif %}
    
    {% if current_user.role.value in ['psychiatrist', 'admin'] %}
        <a href="{{ url_for('psychiatrist_area') }}" class="btn">🧠 Área do Psiquiatra</a>
    {% endif %}
    
    {% if current_user.role.value in ['technician', 'psychiatrist', 'admin'] %}
        <a href="{{ url_for('technician_area') }}" class="btn">🔧 Área Técnica</a>
    {% endif %}
</div>

<h3>🔗 API Testing</h3>
<button onclick="testAPI()" class="btn">Testar API de Sessão</button>
<div id="api-result" style="margin-top: 10px;"></div>

<script>
function testAPI() {
    fetch('/api/session')
        .then(response => response.json())
        .then(data => {
            document.getElementById('api-result').innerHTML = 
                '<pre>' + JSON.stringify(data, null, 2) + '</pre>';
        })
        .catch(error => {
            document.getElementById('api-result').innerHTML = 
                '<div class="flash error">Erro: ' + error + '</div>';
        });
}
</script>
{% endblock %}'''
    
    # Write templates
    with open(templates_dir / 'demo_base.html', 'w', encoding='utf-8') as f:
        f.write(base_template)
    
    with open(templates_dir / 'demo_index.html', 'w', encoding='utf-8') as f:
        f.write(index_template)
    
    with open(templates_dir / 'demo_login.html', 'w', encoding='utf-8') as f:
        f.write(login_template)
    
    with open(templates_dir / 'demo_dashboard.html', 'w', encoding='utf-8') as f:
        f.write(dashboard_template)

if __name__ == '__main__':
    # Create demo templates
    create_demo_templates()
    
    print("🔐 V2RT Authentication Demo Starting...")
    print("=====================================")
    print("📝 Use o admin tool para criar usuários:")
    print("   python admin_auth.py --create-user")
    print()
    print("🌐 Aplicação disponível em: http://localhost:5000")
    print("🔒 Endpoints protegidos:")
    print("   /dashboard  - Requer autenticação")
    print("   /admin      - Requer função admin")
    print("   /psychiatrist - Requer função psychiatrist")
    print("   /technician - Requer função technician")
    print()
    
    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000) 
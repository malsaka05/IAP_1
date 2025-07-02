# V2RT Authentication System
## Sistema de Autenticação Segura para Psiquiatria Forense

### 📋 Visão Geral

O Sistema de Autenticação V2RT foi desenvolvido especificamente para aplicações de psiquiatria forense, oferecendo autenticação segura, controle de acesso baseado em funções e compliance com LGPD (Lei Geral de Proteção de Dados).

### 🔐 Funcionalidades

#### Segurança
- **Autenticação bcrypt**: Hash de senhas com salt aleatório e custo configurável
- **Criptografia AES**: Dados sensíveis criptografados com PBKDF2
- **Gestão de sessões**: Tokens seguros com expiração automática
- **Auditoria completa**: Logs de todas as atividades para compliance

#### Controle de Acesso
- **Funções hierárquicas**: 5 níveis de acesso (viewer → technician → auditor → psychiatrist → admin)
- **Middleware Flask**: Integração transparente com aplicações web
- **Decoradores**: Proteção simples de rotas com `@login_required`, `@admin_required`
- **API segura**: Endpoints protegidos com validação de token

#### Compliance LGPD
- **Auditoria**: Registro completo de acessos e modificações
- **Anonimização**: Capacidade de exclusão segura de dados
- **Consentimento**: Rastreamento de permissões de usuários
- **Criptografia**: Proteção de dados pessoais sensíveis

### 🛠️ Instalação

#### 1. Instalar Dependências
```bash
pip install -r requirements_auth.txt
```

#### 2. Configurar Estrutura de Diretórios
```bash
mkdir -p data/auth
mkdir -p logs
```

#### 3. Criar Primeiro Usuário Admin
```bash
python admin_auth.py --create-user
```

### 📊 Funções do Sistema

| Função | Descrição | Permissões |
|--------|-----------|------------|
| **admin** | Administrador do sistema | Acesso total, gestão de usuários |
| **psychiatrist** | Psiquiatra forense | Acesso clínico, relatórios, avaliações |
| **technician** | Técnico especializado | Processamento de vídeo, transcrições |
| **auditor** | Auditor de compliance | Logs de auditoria, compliance LGPD |
| **viewer** | Visualizador | Acesso somente leitura a relatórios |

### 🔧 Uso da Ferramenta Admin

#### Criar Usuário
```bash
# Modo interativo
python admin_auth.py --create-user

# Ou executar diretamente
python admin_auth.py
```

#### Gerenciar Usuários
```bash
# Listar todos os usuários
python admin_auth.py --list-users

# Reset de senha
python admin_auth.py --reset-password

# Ativar/desativar usuário
python admin_auth.py --toggle-status

# Informações do sistema
python admin_auth.py --system-info

# Exportar lista de usuários
python admin_auth.py --export-users
```

### 🌐 Integração Web (Flask)

#### Configuração Básica
```python
from auth import AuthManager, SessionManager, WebAuthMiddleware
from auth import login_required, admin_required, require_auth

# Inicializar componentes
auth_manager = AuthManager(
    db_path="./data/auth/users.db",
    master_password="sua-senha-mestra"
)

session_manager = SessionManager(auth_manager)
web_auth = WebAuthMiddleware(session_manager)
web_auth.init_app(app)
```

#### Proteger Rotas
```python
@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html')

@app.route('/admin')
@admin_required
def admin_panel():
    return render_template('admin.html')

@app.route('/psychiatrist')
@require_auth(['psychiatrist', 'admin'])
def psychiatrist_area():
    return render_template('psychiatrist.html')
```

#### Login/Logout
```python
@app.route('/login', methods=['POST'])
def login():
    username = request.form['username']
    password = request.form['password']
    
    success, user, message = auth_manager.authenticate_user(
        username, password, request.remote_addr
    )
    
    if success:
        session_token, session_info = session_manager.login_user(user)
        return redirect(url_for('dashboard'))
    else:
        flash(message, 'error')
        return render_template('login.html')

@app.route('/logout')
def logout():
    session_manager.logout_user()
    return redirect(url_for('index'))
```

### 🧪 Demonstração

Execute a aplicação de demonstração:

```bash
python web_app_demo.py
```

Acesse: http://localhost:5000

### 🔒 Configurações de Segurança

#### Senhas
- **Tamanho mínimo**: 8 caracteres
- **Complexidade**: Maiúscula, minúscula, número, caractere especial
- **Expiração**: 90 dias (configurável)
- **Tentativas**: Máximo 5 falhas antes do bloqueio

#### Sessões
- **Duração padrão**: 8 horas
- **Lembrar-me**: 30 dias
- **Cleanup automático**: Sessões expiradas removidas automaticamente
- **Tokens seguros**: 256 bits de entropia

#### Criptografia
- **Senhas**: bcrypt com custo 12
- **Dados**: AES-256 com PBKDF2 (100.000 iterações)
- **Sessões**: SHA-256 para hash de tokens
- **Salt**: Geração criptograficamente segura

### 📁 Estrutura do Projeto

```
src/auth/
├── __init__.py              # Exports principais
├── auth_manager.py          # Gerenciador de usuários e autenticação
├── encryption.py            # Criptografia e senhas
├── session_manager.py       # Gestão de sessões web
└── web_auth.py             # Middleware e decoradores Flask

admin_auth.py               # Ferramenta administrativa CLI
web_app_demo.py            # Aplicação de demonstração
requirements_auth.txt      # Dependências do sistema
```

### 🗄️ Estrutura do Banco de Dados

O sistema utiliza SQLite com dados criptografados:

#### Tabela `users`
- `user_id`: ID único do usuário
- `username`: Nome de usuário (único)
- `email`: Email (único)
- `encrypted_data`: Dados do usuário criptografados
- `created_at`: Data de criação
- `last_updated`: Última atualização

#### Tabela `sessions`
- `session_id`: ID único da sessão
- `user_id`: Referência ao usuário
- `token_hash`: Hash do token de sessão
- `created_at`: Criação da sessão
- `expires_at`: Expiração da sessão
- `ip_address`: IP do cliente
- `user_agent`: User agent do navegador

#### Tabela `login_attempts`
- Registro de todas as tentativas de login
- Inclui sucessos e falhas para auditoria

#### Tabela `audit_log`
- Log completo de atividades do sistema
- Compliance LGPD e rastreabilidade

### 🔐 API de Autenticação

#### Endpoints Disponíveis

```python
# Informações da sessão atual
GET /api/session
Headers: Cookie: v2rt_session=<token>

# Listar usuários (admin apenas)
GET /api/users
Headers: Cookie: v2rt_session=<admin_token>

# Health check
GET /health
```

#### Exemplo de Resposta
```json
{
    "status": "success",
    "session": {
        "user_id": "uuid-here",
        "username": "joao.silva",
        "role": "psychiatrist",
        "full_name": "Dr. João Silva",
        "login_time": "2025-01-07T20:00:00",
        "expires_in": "7h 45m",
        "ip_address": "192.168.1.100"
    }
}
```

### ⚖️ Compliance LGPD

#### Direitos dos Titulares
- **Acesso**: Usuários podem visualizar seus dados
- **Correção**: Dados incorretos podem ser corrigidos
- **Exclusão**: Remoção completa com `delete_user()`
- **Portabilidade**: Exportação via `--export-users`

#### Auditoria
- Todos os acessos são registrados
- Logs incluem IP, timestamp, ação realizada
- Retenção configurável de logs
- Relatórios de atividade disponíveis

#### Segurança
- Dados pessoais sempre criptografados
- Senhas nunca armazenadas em texto plano
- Tokens de sessão com expiração
- Headers de segurança automáticos

### 🚀 Produção

#### Configurações Recomendadas
```python
# Em produção, configure:
app.config.update(
    SECRET_KEY='chave-complexa-de-producao',
    SESSION_COOKIE_SECURE=True,      # HTTPS apenas
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Strict'
)

# Use senha mestra forte
auth_manager = AuthManager(
    db_path="/secure/path/users.db",
    master_password=os.environ['AUTH_MASTER_PASSWORD']
)
```

#### Considerações de Segurança
- Use HTTPS em produção
- Configure firewall para proteger banco de dados
- Monitore logs de auditoria regularmente
- Implemente backup criptografado
- Use rate limiting para APIs

### 📞 Suporte

Para questões técnicas ou suporte:
- Verifique os logs em `./logs/admin_auth.log`
- Execute `python admin_auth.py --system-info` para diagnóstico
- Consulte a documentação de auditoria para compliance

### 🔄 Manutenção

#### Backup
```bash
# Backup do banco de dados
cp data/auth/users.db data/auth/users_backup_$(date +%Y%m%d).db

# Backup dos logs
tar -czf logs_backup_$(date +%Y%m%d).tar.gz logs/
```

#### Limpeza
```bash
# Limpar sessões expiradas (automático, mas pode forçar)
python -c "
from src.auth import AuthManager
auth = AuthManager()
# Limpeza automática executada
"
```

### 📊 Monitoramento

O sistema registra automaticamente:
- Tentativas de login (sucesso/falha)
- Criação/modificação de usuários  
- Atividade de sessões
- Acessos a recursos protegidos
- Violações de segurança

Use `admin_auth.py --system-info` para visão geral do sistema.

---

**V2RT 0.2 Brazilian Portuguese Forensic Psychiatry System**
*Sistema de Autenticação Segura com Compliance LGPD* 
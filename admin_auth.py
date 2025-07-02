#!/usr/bin/env python3
"""
V2RT 0.2 Authentication Admin Tool
Ferramenta de Administração de Usuários

Standalone command-line application for managing users,
passwords, and authentication system configuration.
Separate from main.py for security isolation.
"""

import sys
import os
import argparse
import getpass
from pathlib import Path
from typing import Optional, List
import logging
from datetime import datetime
import json
import msvcrt  # For Windows password input

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from auth import AuthManager, User, UserRole, PasswordManager, DataEncryption

# Setup logging for admin tool
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('./logs/admin_auth.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def secure_input(prompt: str) -> str:
    """
    Cross-platform secure password input that works in Windows PowerShell
    """
    print(prompt, end='', flush=True)
    password = []
    
    try:
        if os.name == 'nt':  # Windows
            while True:
                char = msvcrt.getch()
                if char in [b'\r', b'\n']:  # Enter key
                    break
                elif char == b'\x08':  # Backspace
                    if password:
                        password.pop()
                        print('\b \b', end='', flush=True)  # Erase character
                elif char == b'\x03':  # Ctrl+C
                    print()
                    raise KeyboardInterrupt
                else:
                    password.append(char.decode('utf-8', errors='ignore'))
                    print('*', end='', flush=True)
            print()  # New line after password input
            return ''.join(password)
        else:  # Unix/Linux/Mac
            return getpass.getpass('')
    except (KeyboardInterrupt, EOFError):
        print()
        raise
    except Exception as e:
        print(f"\n⚠️  Erro ao ler senha: {e}")
        return input("Digite a senha (visível): ")

class AuthAdminTool:
    """
    Command-line admin tool for authentication system management
    """
    
    def __init__(self, db_path: str = "./data/auth/users.db", master_password: Optional[str] = None):
        """
        Initialize admin tool
        
        Args:
            db_path: Path to authentication database
            master_password: Master password for encryption
        """
        self.db_path = db_path
        
        # Ensure log directory exists
        Path('./logs').mkdir(exist_ok=True)
        
        # Initialize components
        try:
            self.auth_manager = AuthManager(db_path, master_password)
            self.password_manager = PasswordManager()
            self.data_encryption = DataEncryption(master_password)
            
            print(f"✅ Admin tool initialized with database: {db_path}")
            logger.info(f"Admin tool initialized by user")
            
        except Exception as e:
            print(f"❌ Error initializing admin tool: {e}")
            logger.error(f"Error initializing admin tool: {e}")
            sys.exit(1)
    
    def create_user_interactive(self, username=None, email=None, full_name=None, role=None, department=None, auto_password=False):
        """Interactive user creation"""
        print("\n🔐 Criar Novo Usuário - V2RT Authentication System")
        print("=" * 60)
        
        try:
            # Get user details (use provided values or prompt)
            if not username:
                username = input("Nome de usuário: ").strip()
                if not username:
                    print("❌ Nome de usuário não pode estar vazio")
                    return
            
            if not email:
                email = input("Email: ").strip()
                if not email or "@" not in email:
                    print("❌ Email inválido")
                    return
            
            if not full_name:
                full_name = input("Nome completo: ").strip()
                if not full_name:
                    print("❌ Nome completo não pode estar vazio")
                    return
            
            if department is None:
                department = input("Departamento (opcional): ").strip()
            
            # Role selection
            if not role:
                print("\nFunções disponíveis:")
                print("1. admin - Acesso total ao sistema")
                print("2. psychiatrist - Acesso clínico e relatórios")
                print("3. technician - Processamento de vídeo e transcrição")
                print("4. viewer - Acesso somente leitura")
                print("5. auditor - Logs de auditoria e compliance")
                
                role_choice = input("Escolha a função (1-5): ").strip()
                role_map = {
                    '1': UserRole.ADMIN,
                    '2': UserRole.PSYCHIATRIST,
                    '3': UserRole.TECHNICIAN,
                    '4': UserRole.VIEWER,
                    '5': UserRole.AUDITOR
                }
                
                if role_choice not in role_map:
                    print("❌ Função inválida")
                    return
                
                role_obj = role_map[role_choice]
            else:
                # Convert string role to UserRole enum
                role_obj = UserRole(role)
            
            # Password handling
            if auto_password:
                password = self.password_manager.generate_secure_password(16)
                print(f"\n🔑 Senha gerada automaticamente: {password}")
                print("⚠️  IMPORTANTE: Salve esta senha em local seguro!")
            else:
                print("\nOpções de senha:")
                print("1. Gerar senha segura automaticamente")
                print("2. Definir senha manualmente")
                
                pwd_choice = input("Escolha (1-2): ").strip()
                
                if pwd_choice == '1':
                    password = self.password_manager.generate_secure_password(16)
                    print(f"\n🔑 Senha gerada: {password}")
                    print("⚠️  IMPORTANTE: Salve esta senha em local seguro!")
                    input("Pressione Enter para continuar...")
                elif pwd_choice == '2':
                    try:
                        password = secure_input("Digite a senha: ")
                        password_confirm = secure_input("Confirme a senha: ")
                        
                        if password != password_confirm:
                            print("❌ Senhas não coincidem")
                            return
                        
                        if not password:
                            print("❌ Senha não pode estar vazia")
                            return
                            
                    except (KeyboardInterrupt, EOFError):
                        print("\nOperação cancelada")
                        return
                else:
                    print("❌ Opção inválida")
                    return
            
            # Create user
            success, message = self.auth_manager.create_user(
                username=username,
                email=email,
                password=password,
                role=role_obj,
                full_name=full_name,
                department=department
            )
            
            if success:
                print(f"✅ {message}")
                print(f"👤 Usuário criado: {username} ({role_obj.value})")
                logger.info(f"User created via admin tool: {username}")
            else:
                print(f"❌ {message}")
                logger.error(f"Failed to create user {username}: {message}")
                
        except KeyboardInterrupt:
            print("\n\nOperação cancelada pelo usuário")
        except Exception as e:
            print(f"❌ Erro ao criar usuário: {e}")
            logger.error(f"Error creating user: {e}")
    
    def list_users(self):
        """List all users"""
        print("\n👥 Usuários do Sistema V2RT")
        print("=" * 80)
        
        try:
            users = self.auth_manager.list_users()
            
            if not users:
                print("Nenhum usuário encontrado")
                return
            
            print(f"{'Username':<20} {'Nome Completo':<30} {'Função':<15} {'Email':<25} {'Status'}")
            print("-" * 95)
            
            for user in users:
                status = "🔒 Bloqueado" if user.is_account_locked() else ("✅ Ativo" if user.is_active else "❌ Inativo")
                print(f"{user.username:<20} {user.full_name:<30} {user.role.value:<15} {user.email:<25} {status}")
            
            print(f"\nTotal: {len(users)} usuários")
            
        except Exception as e:
            print(f"❌ Erro ao listar usuários: {e}")
            logger.error(f"Error listing users: {e}")
    
    def reset_password(self):
        """Reset user password"""
        print("\n🔐 Reset de Senha")
        print("=" * 40)
        
        try:
            username = input("Nome de usuário: ").strip()
            if not username:
                print("❌ Nome de usuário não pode estar vazio")
                return
            
            user = self.auth_manager.get_user_by_username(username)
            if not user:
                print("❌ Usuário não encontrado")
                return
            
            print(f"Usuário encontrado: {user.full_name} ({user.email})")
            
            # Password options
            print("\nOpções de nova senha:")
            print("1. Gerar senha segura automaticamente")
            print("2. Definir senha manualmente")
            
            choice = input("Escolha (1-2): ").strip()
            
            if choice == '1':
                new_password = self.password_manager.generate_secure_password(16)
                print(f"\n🔑 Nova senha: {new_password}")
                print("⚠️  IMPORTANTE: Salve esta senha em local seguro!")
            elif choice == '2':
                try:
                    new_password = secure_input("Digite a nova senha: ")
                    new_password_confirm = secure_input("Confirme a nova senha: ")
                    
                    if new_password != new_password_confirm:
                        print("❌ Senhas não coincidem")
                        return
                        
                    if not new_password:
                        print("❌ Senha não pode estar vazia")
                        return
                        
                except (KeyboardInterrupt, EOFError):
                    print("\nOperação cancelada")
                    return
            else:
                print("❌ Opção inválida")
                return
            
            # Validate password strength
            is_valid, errors = self.password_manager.validate_password_strength(new_password)
            if not is_valid:
                print("❌ Senha não atende aos requisitos:")
                for error in errors:
                    print(f"  • {error}")
                return
            
            # Update password
            user.password_hash = self.password_manager.hash_password(new_password)
            user.failed_login_attempts = 0
            user.locked_until = None
            user.password_expires = datetime.now().replace(hour=23, minute=59, second=59) + \
                                   self.auth_manager.password_expiry_days * 24 * 3600  # Convert to timedelta properly
            
            self.auth_manager._update_user(user)
            
            print("✅ Senha alterada com sucesso")
            logger.info(f"Password reset for user: {username}")
            
        except Exception as e:
            print(f"❌ Erro ao resetar senha: {e}")
            logger.error(f"Error resetting password: {e}")
    
    def toggle_user_status(self):
        """Enable/disable user account"""
        print("\n👤 Ativar/Desativar Usuário")
        print("=" * 40)
        
        try:
            username = input("Nome de usuário: ").strip()
            if not username:
                print("❌ Nome de usuário não pode estar vazio")
                return
            
            user = self.auth_manager.get_user_by_username(username)
            if not user:
                print("❌ Usuário não encontrado")
                return
            
            current_status = "ativo" if user.is_active else "inativo"
            new_status = "inativo" if user.is_active else "ativo"
            
            print(f"Usuário: {user.full_name}")
            print(f"Status atual: {current_status}")
            
            confirm = input(f"Confirma alteração para {new_status}? (s/N): ").strip().lower()
            if confirm not in ['s', 'sim', 'y', 'yes']:
                print("Operação cancelada")
                return
            
            user.is_active = not user.is_active
            self.auth_manager._update_user(user)
            
            print(f"✅ Status alterado para: {new_status}")
            logger.info(f"User status changed: {username} -> {new_status}")
            
        except Exception as e:
            print(f"❌ Erro ao alterar status: {e}")
            logger.error(f"Error toggling user status: {e}")
    
    def delete_user(self):
        """Delete user account"""
        print("\n🗑️  Excluir Usuário")
        print("=" * 40)
        print("⚠️  ATENÇÃO: Esta operação é irreversível!")
        
        try:
            username = input("Nome de usuário: ").strip()
            if not username:
                print("❌ Nome de usuário não pode estar vazio")
                return
            
            user = self.auth_manager.get_user_by_username(username)
            if not user:
                print("❌ Usuário não encontrado")
                return
            
            print(f"Usuário: {user.full_name} ({user.email})")
            print(f"Função: {user.role.value}")
            
            # Multiple confirmations for safety
            confirm1 = input("Digite 'EXCLUIR' para confirmar: ").strip()
            if confirm1 != 'EXCLUIR':
                print("Operação cancelada")
                return
            
            confirm2 = input(f"Digite o nome de usuário '{username}' para confirmar: ").strip()
            if confirm2 != username:
                print("Operação cancelada")
                return
            
            # Delete user (need admin user ID - using system for now)
            success, message = self.auth_manager.delete_user(user.user_id, "ADMIN_TOOL")
            
            if success:
                print(f"✅ {message}")
                logger.info(f"User deleted via admin tool: {username}")
            else:
                print(f"❌ {message}")
                logger.error(f"Failed to delete user {username}: {message}")
                
        except Exception as e:
            print(f"❌ Erro ao excluir usuário: {e}")
            logger.error(f"Error deleting user: {e}")
    
    def system_info(self):
        """Display system information"""
        print("\n📊 Informações do Sistema de Autenticação")
        print("=" * 60)
        
        try:
            users = self.auth_manager.list_users()
            
            # Count by role
            role_counts = {}
            active_count = 0
            locked_count = 0
            
            for user in users:
                role = user.role.value
                role_counts[role] = role_counts.get(role, 0) + 1
                
                if user.is_active:
                    active_count += 1
                if user.is_account_locked():
                    locked_count += 1
            
            print(f"Total de usuários: {len(users)}")
            print(f"Usuários ativos: {active_count}")
            print(f"Usuários bloqueados: {locked_count}")
            print(f"Banco de dados: {self.db_path}")
            
            print("\nUsuários por função:")
            for role, count in role_counts.items():
                print(f"  {role}: {count}")
            
            # Database size
            if Path(self.db_path).exists():
                db_size = Path(self.db_path).stat().st_size / 1024  # KB
                print(f"\nTamanho do banco: {db_size:.1f} KB")
            
        except Exception as e:
            print(f"❌ Erro ao obter informações: {e}")
            logger.error(f"Error getting system info: {e}")
    
    def export_users(self):
        """Export users to JSON (non-sensitive data only)"""
        print("\n📤 Exportar Lista de Usuários")
        print("=" * 40)
        
        try:
            users = self.auth_manager.list_users()
            
            export_data = []
            for user in users:
                export_data.append({
                    'username': user.username,
                    'email': user.email,
                    'full_name': user.full_name,
                    'role': user.role.value,
                    'department': user.department,
                    'created_at': user.created_at.isoformat() if user.created_at else None,
                    'last_login': user.last_login.isoformat() if user.last_login else None,
                    'is_active': user.is_active
                })
            
            filename = f"users_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            filepath = Path("./data/exports") / filename
            filepath.parent.mkdir(parents=True, exist_ok=True)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            print(f"✅ Usuários exportados para: {filepath}")
            print(f"Total de usuários: {len(export_data)}")
            logger.info(f"Users exported to {filepath}")
            
        except Exception as e:
            print(f"❌ Erro ao exportar usuários: {e}")
            logger.error(f"Error exporting users: {e}")

def main():
    """Main function for admin tool"""
    parser = argparse.ArgumentParser(
        description="V2RT Authentication Admin Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python admin_auth.py --create-user        # Criar usuário interativo
  python admin_auth.py --list-users         # Listar todos os usuários
  python admin_auth.py --reset-password     # Reset de senha
  python admin_auth.py --system-info        # Informações do sistema
  
Problemas com entrada de senha:
  python admin_auth.py --use-default-password --create-user  # Usar padrão
  python admin_auth.py --master-password "minhasenha"        # Via argumento
  
Criação não-interativa de usuário:
  python admin_auth.py --use-default-password --create-user --auto-password \\
    --username admin --email admin@v2rt.com --full-name "Administrador" --role admin
        """
    )
    
    parser.add_argument('--db-path', default='./data/auth/users.db',
                       help='Caminho para o banco de dados de usuários')
    parser.add_argument('--master-password', 
                       help='Senha mestra para criptografia (será solicitada se não fornecida)')
    parser.add_argument('--use-default-password', action='store_true',
                       help='Usar senha mestra padrão (para desenvolvimento)')
    parser.add_argument('--auto-password', action='store_true',
                       help='Gerar senha automaticamente (sem prompt)')
    parser.add_argument('--username', help='Nome de usuário')
    parser.add_argument('--email', help='Email do usuário')
    parser.add_argument('--full-name', help='Nome completo')
    parser.add_argument('--role', choices=['admin', 'psychiatrist', 'technician', 'viewer', 'auditor'],
                       help='Função do usuário')
    parser.add_argument('--department', help='Departamento (opcional)')
    
    # Actions
    parser.add_argument('--create-user', action='store_true',
                       help='Criar novo usuário (modo interativo)')
    parser.add_argument('--list-users', action='store_true',
                       help='Listar todos os usuários')
    parser.add_argument('--reset-password', action='store_true',
                       help='Reset de senha de usuário')
    parser.add_argument('--toggle-status', action='store_true',
                       help='Ativar/desativar usuário')
    parser.add_argument('--delete-user', action='store_true',
                       help='Excluir usuário (irreversível)')
    parser.add_argument('--system-info', action='store_true',
                       help='Informações do sistema')
    parser.add_argument('--export-users', action='store_true',
                       help='Exportar lista de usuários')
    
    args = parser.parse_args()
    
    # Get master password if not provided
    master_password = args.master_password
    
    if args.use_default_password:
        master_password = None
        print("✅ Usando senha mestra padrão (desenvolvimento)")
    elif not master_password:
        try:
            master_password = secure_input("Senha mestra para criptografia (Enter para padrão): ")
            if not master_password.strip():
                master_password = None
                print("✅ Usando senha mestra padrão")
        except (KeyboardInterrupt, EOFError):
            print("\nOperação cancelada")
            sys.exit(0)
    
    # Initialize admin tool
    admin_tool = AuthAdminTool(args.db_path, master_password)
    
    # Execute action
    try:
        if args.create_user:
            admin_tool.create_user_interactive(
                username=args.username,
                email=args.email,
                full_name=args.full_name,
                role=args.role,
                department=args.department,
                auto_password=args.auto_password
            )
        elif args.list_users:
            admin_tool.list_users()
        elif args.reset_password:
            admin_tool.reset_password()
        elif args.toggle_status:
            admin_tool.toggle_user_status()
        elif args.delete_user:
            admin_tool.delete_user()
        elif args.system_info:
            admin_tool.system_info()
        elif args.export_users:
            admin_tool.export_users()
        else:
            # Interactive menu
            print("\n🔐 V2RT Authentication Admin Tool")
            print("Sistema de Administração de Usuários")
            print("=" * 50)
            
            while True:
                print("\nOpções disponíveis:")
                print("1. Criar usuário")
                print("2. Listar usuários") 
                print("3. Reset de senha")
                print("4. Ativar/desativar usuário")
                print("5. Excluir usuário")
                print("6. Informações do sistema")
                print("7. Exportar usuários")
                print("0. Sair")
                
                choice = input("\nEscolha uma opção (0-7): ").strip()
                
                if choice == '1':
                    admin_tool.create_user_interactive()
                elif choice == '2':
                    admin_tool.list_users()
                elif choice == '3':
                    admin_tool.reset_password()
                elif choice == '4':
                    admin_tool.toggle_user_status()
                elif choice == '5':
                    admin_tool.delete_user()
                elif choice == '6':
                    admin_tool.system_info()
                elif choice == '7':
                    admin_tool.export_users()
                elif choice == '0':
                    print("Saindo do admin tool...")
                    break
                else:
                    print("❌ Opção inválida")
                
                input("\nPressione Enter para continuar...")
                
    except KeyboardInterrupt:
        print("\n\nSaindo...")
    except Exception as e:
        print(f"❌ Erro fatal: {e}")
        logger.error(f"Fatal error in admin tool: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 
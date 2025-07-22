# V2RT Frontend - Sistema de Avaliação Psiquiátrica Forense

Interface web em React para o sistema V2RT de avaliação psiquiátrica forense.

## 🚀 Características

- **Interface Moderna**: Construída com React 18 e TypeScript
- **Componentes UI**: Utiliza shadcn/ui para componentes consistentes
- **Autenticação**: Sistema de login integrado com o backend Flask
- **Dashboard de Pacientes**: Visualização e gestão de pacientes
- **Relatórios**: Visualização de relatórios pré-consulta e finais HCR-20
- **Upload de Vídeo**: Interface para upload e processamento de vídeos de consulta
- **Responsivo**: Interface adaptável para diferentes tamanhos de tela

## 📋 Pré-requisitos

- Node.js 18+ 
- npm ou yarn
- Backend V2RT rodando em `http://localhost:5001`

## 🛠️ Instalação

1. **Instale as dependências:**
   ```bash
   cd frontend
   npm install
   ```

2. **Configure o ambiente de desenvolvimento:**
   ```bash
   # O frontend está configurado para se conectar ao backend em localhost:5001
   # Certifique-se de que o backend Flask está rodando
   ```

## 🏃‍♂️ Execução

### Modo Desenvolvimento
```bash
npm run dev
```
O aplicativo estará disponível em `http://localhost:3000`

### Build para Produção
```bash
npm run build
```
Os arquivos serão gerados na pasta `dist/`

### Preview do Build
```bash
npm run preview
```

## 🔧 Configuração

### Backend API
O frontend está configurado para se comunicar com o backend Flask em:
- **URL Base**: `http://localhost:5001`
- **Endpoints**: `/api/*`

Para alterar a URL do backend, edite o arquivo `src/services/api.ts`:
```typescript
const API_BASE_URL = 'http://localhost:5001';
```

### Autenticação
O sistema utiliza:
- **Cookies de sessão** para autenticação
- **CORS** habilitado para `localhost:3000`
- **Credenciais padrão**: admin / AdminV2RT@2025!

## 📁 Estrutura do Projeto

```
frontend/
├── src/
│   ├── components/          # Componentes reutilizáveis
│   │   ├── ui/             # Componentes base (shadcn/ui)
│   │   ├── Header.tsx      # Cabeçalho da aplicação
│   │   ├── VideoUpload.tsx # Upload de vídeos
│   │   └── ProtectedRoute.tsx # Proteção de rotas
│   ├── contexts/           # Contextos React
│   │   └── AuthContext.tsx # Contexto de autenticação
│   ├── pages/              # Páginas principais
│   │   ├── Login.tsx       # Página de login
│   │   ├── PatientDashboard.tsx # Dashboard de pacientes
│   │   └── ReportViewer.tsx # Visualizador de relatórios
│   ├── services/           # Serviços de API
│   │   └── api.ts          # Cliente HTTP para backend
│   ├── hooks/              # Hooks customizados
│   ├── lib/                # Utilitários
│   └── App.tsx            # Componente principal
├── package.json
└── vite.config.ts         # Configuração do Vite
```

## 🌐 Funcionalidades

### 🔐 Autenticação
- Login com validação
- Gerenciamento de sessão
- Redirecionamento automático
- Logout seguro

### 👥 Dashboard de Pacientes
- Lista de pacientes do sistema
- Busca por nome
- Visualização de status dos relatórios
- Indicadores de risco
- Informações demográficas e médicas

### 📊 Relatórios
- **Pré-Consulta**: Relatórios preliminares em Markdown
- **Final**: Relatórios HCR-20 completos em HTML
- Navegação entre tipos de relatório
- Funcionalidade de impressão

### 🎥 Upload de Vídeo
- Upload de arquivos de vídeo
- Barra de progresso em tempo real
- Monitoramento de status de processamento
- Notificações de conclusão

### 📱 Interface Responsiva
- Design adaptável
- Suporte para dispositivos móveis
- Componentes acessíveis

## 🔗 Integração com Backend

O frontend se integra com o backend Flask através de:

### Endpoints Utilizados
- `POST /api/auth/login` - Autenticação
- `GET /api/patients` - Lista de pacientes
- `GET /api/patients/:id/report/:type` - Relatórios
- `POST /api/patients/:id/upload_video` - Upload de vídeo
- `GET /api/processing_status/:taskId` - Status de processamento

### Gerenciamento de Estado
- **React Query** para cache de API
- **Context API** para autenticação
- **Local State** para UI

## 🎨 Design System

Baseado em:
- **Tailwind CSS** para estilização
- **shadcn/ui** para componentes
- **Lucide React** para ícones
- **Paleta de cores** azul/cinza para interface médica

## 🚀 Próximos Passos

Para produção:
1. Configure variáveis de ambiente para URLs de API
2. Implemente HTTPS
3. Configure CDN para assets estáticos
4. Adicione monitoramento de erros
5. Otimize bundle size

## 🐛 Resolução de Problemas

### Erro de CORS
Certifique-se de que o backend Flask tem CORS configurado para `localhost:3000`

### Erro de Autenticação
Verifique se o backend está rodando e se as credenciais estão corretas

### Upload de Vídeo Falha
Verifique os limites de tamanho de arquivo no backend e frontend

## 📝 Scripts Disponíveis

```bash
npm run dev          # Desenvolvimento
npm run build        # Build para produção
npm run preview      # Preview do build
npm run lint         # Linting
```

## 🤝 Contribuição

1. Mantenha a estrutura de pastas
2. Use TypeScript para type safety
3. Siga as convenções de nomenclatura
4. Teste as integrações com o backend
5. Mantenha a documentação atualizada

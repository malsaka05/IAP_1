# V2RT Frontend - Brazilian Portuguese Forensic Psychiatry Web Interface

Modern React-based web interface for the V2RT 0.2 forensic psychiatry assessment system.

## 🚀 Overview

The V2RT frontend is a production-ready React application that provides a comprehensive web interface for managing forensic psychiatry workflows, including patient management, video processing, report generation, and secure authentication.

### ✅ Key Features

- **🔐 Secure Authentication**: Role-based access control with session management
- **👥 Patient Management**: Complete patient dashboard with search and filtering
- **🎥 Video Processing**: Drag-and-drop video upload with progress monitoring
- **📊 Report Generation**: Interactive report viewing for pre-consultation and HCR-20 assessments
- **📱 Responsive Design**: Mobile-friendly interface with accessibility features
- **🌐 Real-time Updates**: Live progress tracking for video processing and report generation
- **🎨 Modern UI**: Built with shadcn/ui components and Tailwind CSS

## 🏗️ Technology Stack

- **React 18**: Modern component-based UI framework with hooks and context
- **TypeScript**: Type-safe JavaScript for better development experience and fewer bugs
- **Vite**: Lightning-fast build tool and development server
- **shadcn/ui**: High-quality, accessible UI component library
- **Tailwind CSS**: Utility-first CSS framework for rapid styling
- **React Query**: Powerful server state management and caching
- **React Router DOM**: Client-side routing with protected routes
- **Sonner**: Beautiful toast notifications
- **Lucide React**: Modern icon library

## 📋 Prerequisites

- **Node.js**: 18+ (with npm)
- **Backend**: V2RT Flask backend running on `http://localhost:5001`
- **Browser**: Modern browser with ES6+ support

## 🛠️ Installation & Setup

### 1. Install Dependencies

```bash
cd frontend
npm install
```

### 2. Environment Configuration

The frontend is pre-configured to connect to the backend at `http://localhost:5001`. No additional environment setup is required for development.

### 3. Start Development Server

```bash
npm run dev
```

The application will be available at `http://localhost:3000`

### 4. Backend Connection

Ensure the V2RT backend is running:

```bash
# In the main project directory
python src/app.py
```

## 🖥️ Application Structure

```
frontend/
├── src/
│   ├── components/          # Reusable UI components
│   │   ├── ui/             # shadcn/ui base components
│   │   │   ├── button.tsx
│   │   │   ├── card.tsx
│   │   │   ├── dialog.tsx
│   │   │   ├── input.tsx
│   │   │   ├── table.tsx
│   │   │   └── ...
│   │   ├── Header.tsx      # Application header with navigation
│   │   ├── VideoUpload.tsx # Video upload component with progress
│   │   ├── ReportGenerationProgress.tsx
│   │   └── ProtectedRoute.tsx # Route protection wrapper
│   ├── contexts/           # React contexts for global state
│   │   └── AuthContext.tsx # Authentication state management
│   ├── pages/              # Main application pages
│   │   ├── Login.tsx       # Authentication page
│   │   ├── PatientDashboard.tsx # Main patient management interface
│   │   ├── ReportViewer.tsx # Report display and interaction
│   │   └── NotFound.tsx    # 404 error page
│   ├── services/           # API integration layer
│   │   └── api.ts          # Backend API client and types
│   ├── hooks/              # Custom React hooks
│   │   └── use-mobile.tsx  # Mobile device detection
│   ├── lib/                # Utility functions and configurations
│   │   └── utils.ts        # Common utility functions
│   ├── App.tsx            # Main application component
│   ├── main.tsx           # Application entry point
│   └── index.css          # Global styles and Tailwind imports
├── public/                 # Static assets
│   ├── favicon.ico
│   └── placeholder.svg
├── package.json           # Dependencies and scripts
├── vite.config.ts        # Vite configuration
├── tailwind.config.js    # Tailwind CSS configuration
└── postcss.config.js     # PostCSS configuration
```

## 🔐 Authentication System

### Login Flow

1. **Login Page**: Clean, professional login interface
2. **Credential Validation**: Secure authentication with backend
3. **Session Management**: Automatic session handling with cookies
4. **Role-Based Access**: Different views based on user role
5. **Auto-Logout**: Session expiration with graceful handling

### Default Credentials

```
Username: admin
Password: AdminV2RT@2025!
```

### User Roles

| Role | Description | Access Level |
|------|-------------|-------------|
| **admin** | System administrator | Full access to all features |
| **psychiatrist** | Forensic psychiatrist | Patient management, report generation |
| **technician** | Technical specialist | Video processing, transcription |
| **auditor** | Compliance auditor | Audit logs, compliance reports |
| **viewer** | Read-only user | View reports and patient information |

## 👥 Patient Management Features

### Patient Dashboard

- **📋 Patient List**: Comprehensive table with search and filtering
- **🔍 Search Functionality**: Real-time search by name, ID, or diagnosis
- **📊 Status Indicators**: Visual indicators for report completion status
- **⚠️ Risk Assessment**: Color-coded risk level indicators
- **📱 Responsive Table**: Mobile-friendly table with horizontal scrolling

### Patient Information Display

- **Basic Demographics**: Name, age, gender, occupation
- **Medical Information**: Primary diagnosis, current medications
- **Legal Status**: Court orders, current legal situation
- **Risk Factors**: Historical, clinical, and management factors
- **Report Status**: Pre-consultation and final report availability

## 🎥 Video Processing Interface

### Upload Component

- **🎯 Drag & Drop**: Intuitive file drop zone
- **📁 File Browser**: Traditional file selection option
- **✅ File Validation**: Automatic validation of video formats
- **📊 Progress Tracking**: Real-time upload progress with percentage
- **🔄 Processing Status**: Live updates on transcription and diarization

### Supported Formats

- **Video**: .mp4, .avi, .mov, .mkv
- **Audio**: .wav, .mp3, .m4a, .flac
- **Max Size**: 2GB per file
- **Processing**: Automatic GPU-accelerated transcription

### Processing Pipeline

1. **Upload**: Secure file transfer to backend
2. **Validation**: Format and size verification
3. **Transcription**: Whisper-based Portuguese transcription
4. **Diarization**: Speaker identification and labeling
5. **Integration**: Automatic RAG pipeline integration
6. **Notification**: Real-time progress updates

## 📊 Report Viewing System

### Report Types

#### Pre-Consultation Reports
- **Format**: Markdown with rich formatting
- **Content**: Medical history analysis, risk assessment
- **Features**: Collapsible sections, search functionality
- **Export**: Print-friendly formatting

#### Final HCR-20 Reports
- **Format**: Interactive HTML with navigation
- **Content**: Complete 20-item risk assessment
- **Evidence**: Hyperlinked evidence references
- **Features**: Clickable risk factors, detailed scoring

### Report Features

- **🔗 Hyperlinked Evidence**: Clickable references to source material
- **📊 Risk Visualization**: Color-coded risk level indicators
- **🖨️ Print Support**: Optimized printing layouts
- **💾 Export Options**: PDF generation (future enhancement)
- **📱 Mobile Responsive**: Full functionality on mobile devices

## 🎨 UI/UX Design System

### Design Principles

- **Accessibility**: WCAG 2.1 AA compliance
- **Consistency**: Unified component library
- **Performance**: Optimized loading and interactions
- **Medical Focus**: Professional, clinical appearance
- **Brazilian Context**: Portuguese language support

### Color Scheme

```css
/* Primary medical blue palette */
--primary: 217 91% 60%      /* Medical blue */
--secondary: 215 25% 27%    /* Professional dark blue */
--success: 142 76% 36%      /* Medical green */
--warning: 38 92% 50%       /* Attention yellow */
--destructive: 0 84% 60%    /* Alert red */
--muted: 215 16% 47%        /* Neutral gray */
```

### Typography

- **Headings**: Inter font family for clarity
- **Body**: System font stack for performance
- **Code**: Monospace for technical content
- **Medical Terms**: Consistent styling for Portuguese medical terminology

## 🔧 Development Guide

### Available Scripts

```bash
# Development
npm run dev          # Start development server with hot reload
npm run build        # Build for production
npm run preview      # Preview production build locally
npm run lint         # Run ESLint for code quality

# Type Checking
npm run typecheck    # TypeScript type checking
```

### Development Workflow

1. **Component Development**: Create components in appropriate directories
2. **Type Safety**: Use TypeScript interfaces for all props and data
3. **API Integration**: Use the centralized API client in `services/api.ts`
4. **State Management**: Use React Query for server state, Context for UI state
5. **Styling**: Use Tailwind classes with consistent design system

### Adding New Features

#### 1. Create Component

```typescript
// src/components/NewFeature.tsx
import React from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';

interface NewFeatureProps {
  data: SomeDataType;
}

export const NewFeature: React.FC<NewFeatureProps> = ({ data }) => {
  return (
    <Card>
      <CardHeader>
        <CardTitle>New Feature</CardTitle>
      </CardHeader>
      <CardContent>
        {/* Feature content */}
      </CardContent>
    </Card>
  );
};
```

#### 2. Add API Integration

```typescript
// src/services/api.ts
export const api = {
  // Existing methods...
  
  newFeature: {
    getData: async (): Promise<SomeDataType> => {
      const response = await fetch(`${API_BASE_URL}/api/new-feature`);
      return response.json();
    }
  }
};
```

#### 3. Create Page/Route

```typescript
// src/pages/NewFeaturePage.tsx
import { NewFeature } from '@/components/NewFeature';
import { useQuery } from '@tanstack/react-query';
import { api } from '@/services/api';

export const NewFeaturePage: React.FC = () => {
  const { data, isLoading } = useQuery({
    queryKey: ['newFeature'],
    queryFn: api.newFeature.getData
  });

  if (isLoading) return <div>Loading...</div>;

  return <NewFeature data={data} />;
};
```

## 🔗 API Integration

### Backend Endpoints

```typescript
// API endpoint structure
const API_ENDPOINTS = {
  auth: {
    login: 'POST /api/auth/login',
    logout: 'POST /api/auth/logout',
    currentUser: 'GET /api/session'
  },
  patients: {
    list: 'GET /api/patients',
    details: 'GET /api/patients/:id',
    uploadVideo: 'POST /api/patients/:id/upload_video',
    generateReport: 'POST /api/patients/:id/generate_report',
    getReport: 'GET /api/patients/:id/report/:type'
  },
  system: {
    health: 'GET /health',
    processingStatus: 'GET /api/processing_status/:taskId'
  }
};
```

### Error Handling

```typescript
// Centralized error handling
try {
  const response = await api.patients.list();
  // Handle success
} catch (error) {
  if (error.status === 401) {
    // Redirect to login
  } else if (error.status === 403) {
    // Show access denied
  } else {
    // Show generic error
  }
}
```

## 🧪 Testing Strategy

### Component Testing

```bash
# Run component tests (when implemented)
npm run test

# Watch mode for development
npm run test:watch
```

### Manual Testing Checklist

- [ ] **Authentication**: Login/logout flows
- [ ] **Patient Management**: Search, filter, view patients
- [ ] **Video Upload**: File upload with progress tracking
- [ ] **Report Generation**: Generate and view reports
- [ ] **Responsive Design**: Test on mobile devices
- [ ] **Error Handling**: Network errors, invalid data
- [ ] **Performance**: Loading times, large datasets

### E2E Testing

```bash
# Cypress E2E tests (when configured)
npm run e2e

# Interactive mode
npm run e2e:open
```

## 🚀 Production Deployment

### Build Process

```bash
# Create production build
npm run build

# Files will be generated in dist/
```

### Deployment Considerations

- **Static Hosting**: Can be deployed to any static hosting service
- **Environment Variables**: Configure backend URL for production
- **HTTPS**: Required for production authentication
- **CDN**: Consider CDN for static assets
- **Caching**: Configure appropriate cache headers

### Environment Configuration

```typescript
// Production environment variables
const config = {
  API_BASE_URL: process.env.NODE_ENV === 'production' 
    ? 'https://your-domain.com'
    : 'http://localhost:5001',
  APP_NAME: 'V2RT - Forensic Psychiatry System',
  VERSION: '0.2.0'
};
```

## 🐛 Troubleshooting

### Common Issues

#### Backend Connection Failed
```bash
# Check if backend is running
curl http://localhost:5001/health

# Restart backend
python src/app.py
```

#### CORS Errors
- Ensure backend CORS is configured for `http://localhost:3000`
- Check browser network tab for specific CORS errors

#### Build Failures
```bash
# Clear node modules and reinstall
rm -rf node_modules
rm package-lock.json
npm install
```

#### TypeScript Errors
```bash
# Run type checking
npm run typecheck

# Fix common issues
npm run lint --fix
```

### Performance Issues

- **Large Patient Lists**: Implement pagination (future enhancement)
- **Video Upload**: Implement chunked upload for large files
- **Report Loading**: Add skeleton loaders for better UX
- **Memory Usage**: Monitor for memory leaks in development

## 📱 Mobile Responsiveness

### Breakpoints

```css
/* Tailwind CSS breakpoints used */
sm: 640px    /* Small devices */
md: 768px    /* Medium devices */
lg: 1024px   /* Large devices */
xl: 1280px   /* Extra large devices */
```

### Mobile Features

- **Touch-friendly**: Large touch targets for mobile interaction
- **Responsive Tables**: Horizontal scrolling for data tables
- **Mobile Navigation**: Collapsible navigation menu
- **Touch Gestures**: Swipe gestures for report navigation
- **Viewport Optimization**: Proper viewport meta tags

## 🤝 Contributing

### Code Standards

- **TypeScript**: All new code must use TypeScript
- **ESLint**: Follow configured linting rules
- **Prettier**: Use consistent code formatting
- **Component Structure**: Follow established patterns
- **Documentation**: Update README for new features

### Pull Request Process

1. Create feature branch from main
2. Implement feature with tests
3. Update documentation
4. Submit pull request with description
5. Code review and testing
6. Merge after approval

---

**🎉 V2RT Frontend - Modern Web Interface for Forensic Psychiatry**  
**🚀 React + TypeScript • 🔐 Secure Authentication • 📊 Interactive Reports • 📱 Mobile Ready**

*Latest Update: January 2025 - Complete production-ready web interface with authentication and patient management*

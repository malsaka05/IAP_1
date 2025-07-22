import React, { useState, useEffect } from 'react';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { Upload, CheckCircle, Clock, AlertCircle } from 'lucide-react';
import { toast } from '@/hooks/use-toast';
import { patientsAPI, processingAPI, ProcessingTask } from '../services/api';

interface VideoUploadProps {
  patientId: string;
  onUploadComplete: () => void;
}

type ProcessingStatus = 'idle' | 'uploading' | 'processing' | 'completed' | 'error';

const VideoUpload: React.FC<VideoUploadProps> = ({ patientId, onUploadComplete }) => {
  const [status, setStatus] = useState<ProcessingStatus>('idle');
  const [progress, setProgress] = useState(0);
  const [fileName, setFileName] = useState('');
  const [taskId, setTaskId] = useState<string | null>(null);
  const [processingMessage, setProcessingMessage] = useState('');

  // Poll for processing status when we have a task ID
  useEffect(() => {
    if (!taskId || status === 'completed' || status === 'error') {
      return;
    }

    const pollStatus = async () => {
      try {
        const taskStatus: ProcessingTask = await processingAPI.getStatus(taskId);
        
        setProcessingMessage(taskStatus.message);
        
        if (taskStatus.status === 'completed') {
          setStatus('completed');
          setProgress(100);
          toast({
            title: "Processamento concluído",
            description: "O relatório HCR-20 está pronto para visualização.",
          });
          onUploadComplete();
        } else if (taskStatus.status === 'failed') {
          setStatus('error');
          toast({
            title: "Erro no processamento",
            description: taskStatus.message || "Falha durante o processamento do vídeo.",
            variant: "destructive",
          });
        } else if (taskStatus.status === 'processing') {
          setStatus('processing');
          setProgress(taskStatus.progress || 50);
        }
      } catch (error: any) {
        console.error('Error polling status:', error);
        if (error.response?.status === 404) {
          // Task not found, might have completed
          setStatus('error');
          toast({
            title: "Erro de processamento",
            description: "Não foi possível verificar o status do processamento.",
            variant: "destructive",
          });
        }
      }
    };

    // Poll every 2 seconds
    const interval = setInterval(pollStatus, 2000);
    
    // Initial poll
    pollStatus();
    
    return () => clearInterval(interval);
  }, [taskId, status, onUploadComplete]);

  const handleFileUpload = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;

    if (!file.type.startsWith('video/')) {
      toast({
        title: "Erro no arquivo",
        description: "Por favor, selecione um arquivo de vídeo válido.",
        variant: "destructive",
      });
      return;
    }

    // Check file size (optional - adjust limit as needed)
    const maxSize = 500 * 1024 * 1024; // 500MB
    if (file.size > maxSize) {
      toast({
        title: "Arquivo muito grande",
        description: "O arquivo deve ter no máximo 500MB.",
        variant: "destructive",
      });
      return;
    }

    setFileName(file.name);
    setStatus('uploading');
    setProgress(0);
    setProcessingMessage('Enviando arquivo...');

    try {
      // Simulate upload progress for better UX
      const progressInterval = setInterval(() => {
        setProgress(prev => Math.min(prev + 10, 90));
      }, 200);

      // Upload video to backend
      const response = await patientsAPI.uploadVideo(patientId, file);
      
      clearInterval(progressInterval);
      setProgress(100);
      
      if (response.success && response.task_id) {
        setTaskId(response.task_id);
        setStatus('processing');
        setProgress(0);
        setProcessingMessage(response.message || 'Processamento iniciado...');
        
        toast({
          title: "Upload concluído",
          description: "Vídeo enviado com sucesso. Iniciando processamento...",
        });
      } else {
        throw new Error('Resposta inválida do servidor');
      }

    } catch (error: any) {
      setStatus('error');
      const errorMessage = error.response?.data?.error || error.message || 'Erro desconhecido';
      
      toast({
        title: "Erro no upload",
        description: errorMessage,
        variant: "destructive",
      });
    }
  };

  const getStatusIcon = () => {
    switch (status) {
      case 'uploading':
      case 'processing':
        return <Clock className="w-5 h-5 text-blue-600 animate-spin" />;
      case 'completed':
        return <CheckCircle className="w-5 h-5 text-green-600" />;
      case 'error':
        return <AlertCircle className="w-5 h-5 text-red-600" />;
      default:
        return <Upload className="w-5 h-5 text-gray-600" />;
    }
  };

  const getStatusText = () => {
    switch (status) {
      case 'uploading':
        return 'Enviando vídeo...';
      case 'processing':
        return 'Processando análise HCR-20...';
      case 'completed':
        return 'Análise concluída';
      case 'error':
        return 'Erro no processamento';
      default:
        return 'Enviar vídeo da consulta';
    }
  };

  const resetUpload = () => {
    setStatus('idle');
    setProgress(0);
    setFileName('');
    setTaskId(null);
    setProcessingMessage('');
  };

  if (status === 'idle') {
    return (
      <div className="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center hover:border-blue-400 transition-colors">
        <input
          type="file"
          id={`video-upload-${patientId}`}
          accept="video/*"
          onChange={handleFileUpload}
          className="hidden"
        />
        <label htmlFor={`video-upload-${patientId}`} className="cursor-pointer">
          <Upload className="w-12 h-12 text-gray-400 mx-auto mb-4" />
          <p className="text-lg font-medium text-gray-900 mb-2">
            Enviar Vídeo da Consulta
          </p>
          <p className="text-gray-500 mb-2">
            Clique para selecionar ou arraste o arquivo de vídeo aqui
          </p>
          <p className="text-xs text-gray-400 mb-4">
            Formatos aceitos: MP4, AVI, MOV, MKV, WMV (máx. 500MB)
          </p>
          <Button className="mt-4">
            Selecionar Arquivo
          </Button>
        </label>
      </div>
    );
  }

  return (
    <div className="bg-white rounded-lg border p-6">
      <div className="flex items-center space-x-3 mb-4">
        {getStatusIcon()}
        <div className="flex-1">
          <h3 className="font-medium text-gray-900">{getStatusText()}</h3>
          {fileName && (
            <p className="text-sm text-gray-500">{fileName}</p>
          )}
          {processingMessage && (
            <p className="text-xs text-gray-400 mt-1">{processingMessage}</p>
          )}
        </div>
      </div>
      
      {(status === 'uploading' || status === 'processing') && (
        <div className="space-y-2">
          <Progress value={progress} className="w-full" />
          <p className="text-sm text-gray-600 text-center">
            {status === 'uploading' 
              ? `${Math.round(progress)}% enviado` 
              : status === 'processing'
              ? 'Processando com IA - isso pode levar alguns minutos...'
              : 'Aguardando processamento...'}
          </p>
        </div>
      )}
      
      {status === 'completed' && (
        <div className="text-center">
          <p className="text-green-600 font-medium">
            ✓ Relatório HCR-20 gerado com sucesso
          </p>
          <p className="text-sm text-gray-500 mt-1">
            O relatório final está disponível para visualização
          </p>
        </div>
      )}
      
      {status === 'error' && (
        <div className="text-center">
          <p className="text-red-600 mb-3">
            Erro durante o processamento
          </p>
          {processingMessage && (
            <p className="text-sm text-gray-600 mb-3">
              {processingMessage}
            </p>
          )}
          <Button 
            variant="outline" 
            onClick={resetUpload}
          >
            Tentar Novamente
          </Button>
        </div>
      )}
    </div>
  );
};

export default VideoUpload;
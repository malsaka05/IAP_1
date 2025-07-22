import React, { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Progress } from '@/components/ui/progress';
import { Upload, CheckCircle, Clock, AlertCircle } from 'lucide-react';
import { toast } from '@/hooks/use-toast';

interface VideoUploadProps {
  patientId: number;
  onUploadComplete: () => void;
}

type ProcessingStatus = 'idle' | 'uploading' | 'processing' | 'completed' | 'error';

const VideoUpload: React.FC<VideoUploadProps> = ({ patientId, onUploadComplete }) => {
  const [status, setStatus] = useState<ProcessingStatus>('idle');
  const [progress, setProgress] = useState(0);
  const [fileName, setFileName] = useState('');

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

    setFileName(file.name);
    setStatus('uploading');
    setProgress(0);

    try {
      // Simulate upload progress
      const uploadInterval = setInterval(() => {
        setProgress(prev => {
          if (prev >= 100) {
            clearInterval(uploadInterval);
            setStatus('processing');
            simulateProcessing();
            return 100;
          }
          return prev + 10;
        });
      }, 200);

      // Here you would integrate with your Python backend
      // Example API call:
      // const formData = new FormData();
      // formData.append('video', file);
      // formData.append('patientId', patientId.toString());
      // 
      // const response = await fetch('/api/upload-video', {
      //   method: 'POST',
      //   body: formData
      // });

    } catch (error) {
      setStatus('error');
      toast({
        title: "Erro no upload",
        description: "Falha ao enviar o vídeo. Tente novamente.",
        variant: "destructive",
      });
    }
  };

  const simulateProcessing = () => {
    // Simulate backend processing
    setTimeout(() => {
      setStatus('completed');
      toast({
        title: "Processamento concluído",
        description: "O relatório HCR-20 está pronto para visualização.",
      });
      onUploadComplete();
    }, 3000);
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

  if (status === 'idle') {
    return (
      <div className="border-2 border-dashed border-gray-300 rounded-lg p-8 text-center hover:border-blue-400 transition-colors">
        <input
          type="file"
          id="video-upload"
          accept="video/*"
          onChange={handleFileUpload}
          className="hidden"
        />
        <label htmlFor="video-upload" className="cursor-pointer">
          <Upload className="w-12 h-12 text-gray-400 mx-auto mb-4" />
          <p className="text-lg font-medium text-gray-900 mb-2">
            Enviar Vídeo da Consulta
          </p>
          <p className="text-gray-500">
            Clique para selecionar ou arraste o arquivo de vídeo aqui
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
        </div>
      </div>
      
      {(status === 'uploading' || status === 'processing') && (
        <div className="space-y-2">
          <Progress value={status === 'uploading' ? progress : 50} className="w-full" />
          <p className="text-sm text-gray-600 text-center">
            {status === 'uploading' 
              ? `${progress}% enviado` 
              : 'Analisando dados com protocolo HCR-20...'}
          </p>
        </div>
      )}
      
      {status === 'completed' && (
        <div className="text-center">
          <p className="text-green-600 font-medium">
            ✓ Relatório HCR-20 gerado com sucesso
          </p>
        </div>
      )}
      
      {status === 'error' && (
        <div className="text-center">
          <p className="text-red-600 mb-3">
            Erro durante o processamento
          </p>
          <Button 
            variant="outline" 
            onClick={() => {
              setStatus('idle');
              setProgress(0);
              setFileName('');
            }}
          >
            Tentar Novamente
          </Button>
        </div>
      )}
    </div>
  );
};

export default VideoUpload;
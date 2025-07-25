import React, { useState, useEffect } from 'react';
import { Progress } from '@/components/ui/progress';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { CheckCircle, XCircle, RefreshCw, FileText } from 'lucide-react';
import { patientsAPI } from '@/services/api';

interface ReportGenerationProgressProps {
  patientId: string;
  patientName: string;
  onComplete: () => void;
  onViewReport: () => void;
}

interface GenerationStatus {
  task_id: string;
  status: 'in_progress' | 'completed' | 'error';
  progress: number;
  message: string;
  started_at: string;
  completed_at?: string;
  error?: string;
  report_path?: string;
  report_filename?: string;
}

export const ReportGenerationProgress: React.FC<ReportGenerationProgressProps> = ({
  patientId,
  patientName,
  onComplete,
  onViewReport
}) => {
  const [status, setStatus] = useState<GenerationStatus | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [hasStarted, setHasStarted] = useState(false);

  // Poll for status updates when generation is in progress
  useEffect(() => {
    let intervalId: NodeJS.Timeout;

    if (hasStarted && status && status.status === 'in_progress') {
      intervalId = setInterval(async () => {
        try {
          const response = await patientsAPI.getReportGenerationStatus(patientId);
          setStatus(response.status);
          
          if (response.status.status === 'completed') {
            setIsGenerating(false);
            // Call onComplete immediately to refresh the patient list
            onComplete();
          } else if (response.status.status === 'error') {
            setIsGenerating(false);
          }
        } catch (error) {
          console.error('Error polling status:', error);
          // If we can't get status, assume it's not running anymore
          setIsGenerating(false);
          setHasStarted(false);
        }
      }, 2000); // Poll every 2 seconds
    }

    return () => {
      if (intervalId) {
        clearInterval(intervalId);
      }
    };
  }, [hasStarted, status, patientId, onComplete]);

  const handleGenerateReport = async () => {
    try {
      setIsGenerating(true);
      setHasStarted(true);
      
      const response = await patientsAPI.generatePreConsultationReport(patientId);
      setStatus(response.status);
    } catch (error: any) {
      console.error('Error starting report generation:', error);
      setIsGenerating(false);
      setHasStarted(false);
      
      // Handle case where generation is already in progress
      if (error.response?.status === 200 && error.response?.data?.status) {
        setStatus(error.response.data.status);
        setIsGenerating(true);
        setHasStarted(true);
      }
    }
  };

  const getStatusIcon = () => {
    if (!status) return null;
    
    switch (status.status) {
      case 'in_progress':
        return <RefreshCw className="h-5 w-5 text-blue-600 animate-spin" />;
      case 'completed':
        return <CheckCircle className="h-5 w-5 text-green-600" />;
      case 'error':
        return <XCircle className="h-5 w-5 text-red-600" />;
      default:
        return null;
    }
  };

  const getStatusColor = () => {
    if (!status) return 'bg-gray-200';
    
    switch (status.status) {
      case 'in_progress':
        return 'bg-blue-600';
      case 'completed':
        return 'bg-green-600';
      case 'error':
        return 'bg-red-600';
      default:
        return 'bg-gray-200';
    }
  };

  if (!hasStarted) {
    return (
      <Card className="w-full">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <FileText className="h-5 w-5" />
            Relatório Pré-Consulta
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-center space-y-4">
            <p className="text-gray-600">
              Nenhum relatório preliminar encontrado para {patientName}.
            </p>
            <Button 
              onClick={handleGenerateReport}
              disabled={isGenerating}
              className="w-full"
            >
              {isGenerating ? (
                <>
                  <RefreshCw className="mr-2 h-4 w-4 animate-spin" />
                  Iniciando geração...
                </>
              ) : (
                <>
                  <FileText className="mr-2 h-4 w-4" />
                  Gerar Relatório Pré-Consulta
                </>
              )}
            </Button>
          </div>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          {getStatusIcon()}
          Geração do Relatório Pré-Consulta
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="space-y-2">
          <div className="flex justify-between text-sm">
            <span>Progresso</span>
            <span>{status?.progress || 0}%</span>
          </div>
          <Progress 
            value={status?.progress || 0} 
            className={`w-full h-3`}
          />
        </div>

        <div className="space-y-2">
          <p className="text-sm text-gray-600">
            <strong>Status:</strong> {status?.message || 'Preparando...'}
          </p>
          
          {status?.started_at && (
            <p className="text-xs text-gray-500">
              Iniciado em: {new Date(status.started_at).toLocaleString('pt-BR')}
            </p>
          )}
        </div>

        {status?.status === 'completed' && (
          <div className="space-y-3 pt-4 border-t">
            <div className="flex items-center gap-2 text-green-600">
              <CheckCircle className="h-5 w-5" />
              <span className="font-medium">Relatório gerado com sucesso!</span>
            </div>
            <Button 
              onClick={async () => {
                // Small delay to ensure the patient list is refreshed first
                await new Promise(resolve => setTimeout(resolve, 1000));
                onViewReport();
              }}
              className="w-full"
              variant="outline"
            >
              <FileText className="mr-2 h-4 w-4" />
              Visualizar Relatório
            </Button>
          </div>
        )}

        {status?.status === 'error' && (
          <div className="space-y-3 pt-4 border-t">
            <div className="flex items-center gap-2 text-red-600">
              <XCircle className="h-5 w-5" />
              <span className="font-medium">Erro na geração do relatório</span>
            </div>
            {status.error && (
              <p className="text-sm text-red-600 bg-red-50 p-2 rounded">
                {status.error}
              </p>
            )}
            <Button 
              onClick={() => {
                setHasStarted(false);
                setStatus(null);
                setIsGenerating(false);
              }}
              variant="outline"
              className="w-full"
            >
              Tentar Novamente
            </Button>
          </div>
        )}
      </CardContent>
    </Card>
  );
};

export default ReportGenerationProgress; 
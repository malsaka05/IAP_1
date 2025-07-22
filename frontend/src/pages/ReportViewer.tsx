
import React, { useState, useEffect } from 'react';
import { useParams, useNavigate, useSearchParams } from 'react-router-dom';
import { Button } from '@/components/ui/button';
import { ArrowLeft, Calendar, User, FileText, AlertTriangle, RefreshCw } from 'lucide-react';
import { toast } from '@/hooks/use-toast';
import Header from '@/components/Header';
import { patientsAPI, Report, formatDate } from '../services/api';

const ReportViewer = () => {
  const { patientId } = useParams();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const reportType = searchParams.get('type') as 'pre' | 'final' || 'pre';
  
  const [report, setReport] = useState<Report | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const fetchReport = async () => {
      if (!patientId) {
        setError('ID do paciente não fornecido');
        setIsLoading(false);
        return;
      }

      try {
        setIsLoading(true);
        setError(null);
        
        const reportData = await patientsAPI.getReport(
          patientId, 
          reportType === 'final' ? 'final' : 'pre_consultation'
        );
        
        setReport(reportData);
      } catch (error: any) {
        console.error('Error fetching report:', error);
        const errorMessage = error.response?.data?.error || 'Erro ao carregar relatório';
        setError(errorMessage);
        
        toast({
          title: "Erro ao carregar relatório",
          description: errorMessage,
          variant: "destructive",
        });
      } finally {
        setIsLoading(false);
      }
    };

    fetchReport();
  }, [patientId, reportType]);

  const handleRefresh = () => {
    if (patientId) {
      setIsLoading(true);
      // Trigger re-fetch by updating the effect dependency
      window.location.reload();
    }
  };

  if (isLoading) {
    return (
      <div className="min-h-screen bg-gray-50">
        <Header />
        <main className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
          <div className="flex items-center justify-center py-12">
            <div className="text-center">
              <RefreshCw className="mx-auto h-12 w-12 text-gray-400 animate-spin mb-4" />
              <p className="text-gray-600">Carregando relatório...</p>
            </div>
          </div>
        </main>
      </div>
    );
  }

  if (error || !report) {
    return (
      <div className="min-h-screen bg-gray-50">
        <Header />
        <main className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
          <div className="mb-6">
            <Button
              variant="outline"
              onClick={() => navigate('/dashboard')}
              className="mb-4"
            >
              <ArrowLeft className="w-4 h-4 mr-2" />
              Voltar ao Dashboard
            </Button>
          </div>
          <div className="bg-white rounded-lg shadow-sm border p-8 text-center">
            <AlertTriangle className="mx-auto h-12 w-12 text-red-500 mb-4" />
            <h2 className="text-xl font-semibold text-gray-900 mb-2">
              Erro ao carregar relatório
            </h2>
            <p className="text-gray-600 mb-4">
              {error || 'Relatório não encontrado'}
            </p>
            <div className="space-x-4">
              <Button
                variant="outline"
                onClick={() => navigate('/dashboard')}
              >
                Voltar ao Dashboard
              </Button>
              <Button onClick={handleRefresh}>
                Tentar Novamente
              </Button>
            </div>
          </div>
        </main>
      </div>
    );
  }

  const getReportTitle = () => {
    if (reportType === 'final') {
      return 'RELATÓRIO FINAL - AVALIAÇÃO FORENSE HCR-20';
    } else {
      return 'RELATÓRIO PRÉ-CONSULTA - AVALIAÇÃO PRELIMINAR';
    }
  };

  return (
    <div className="min-h-screen bg-gray-50">
      <Header />
      
      <main className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="mb-6">
          <div className="flex justify-between items-center">
            <Button
              variant="outline"
              onClick={() => navigate('/dashboard')}
              className="mb-4"
            >
              <ArrowLeft className="w-4 h-4 mr-2" />
              Voltar ao Dashboard
            </Button>
            
            <div className="flex items-center space-x-2">
              <Button
                variant="outline"
                size="sm"
                onClick={handleRefresh}
                className="flex items-center space-x-2"
              >
                <RefreshCw className="w-4 h-4" />
                <span>Atualizar</span>
              </Button>
            </div>
          </div>
        </div>

        <div className="bg-white rounded-lg shadow-sm border">
          {/* Header do Relatório */}
          <div className="border-b p-6">
            <div className="flex justify-between items-start mb-4">
              <h1 className="text-2xl font-bold text-gray-900">
                {getReportTitle()}
              </h1>
              <div className="flex items-center space-x-2 text-sm text-gray-500">
                <FileText className="w-4 h-4" />
                <span>Tipo: {reportType === 'final' ? 'Final' : 'Pré-Consulta'}</span>
              </div>
            </div>
            
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
              <div className="space-y-2">
                <div className="flex items-center">
                  <User className="w-4 h-4 mr-2 text-gray-500" />
                  <span className="font-medium">Paciente ID:</span>
                  <span className="ml-2">{report.patient_id}</span>
                </div>
                <div className="flex items-center">
                  <Calendar className="w-4 h-4 mr-2 text-gray-500" />
                  <span className="font-medium">Última Modificação:</span>
                  <span className="ml-2">{formatDate(report.last_modified)}</span>
                </div>
              </div>
              <div className="space-y-2">
                <div>
                  <span className="font-medium">Arquivo:</span>
                  <span className="ml-2 text-xs text-gray-600">{report.filename}</span>
                </div>
                <div>
                  <span className="font-medium">Sistema:</span>
                  <span className="ml-2">V2RT 0.2 - Sistema Forense</span>
                </div>
              </div>
            </div>
          </div>

          {/* Conteúdo do Relatório */}
          <div className="p-6">
            <div 
              className="prose prose-sm max-w-none"
              dangerouslySetInnerHTML={{ __html: report.content }}
            />
          </div>
        </div>

        {/* Actions */}
        <div className="mt-6 flex justify-center space-x-4">
          <Button
            variant="outline"
            onClick={() => window.print()}
            className="flex items-center space-x-2"
          >
            <FileText className="w-4 h-4" />
            <span>Imprimir Relatório</span>
          </Button>
          
          {reportType === 'pre' && (
            <Button
              onClick={() => navigate(`/relatorio/${patientId}?type=final`)}
              className="flex items-center space-x-2"
            >
              <FileText className="w-4 h-4" />
              <span>Ver Relatório Final</span>
            </Button>
          )}
          
          {reportType === 'final' && (
            <Button
              variant="outline"
              onClick={() => navigate(`/relatorio/${patientId}?type=pre`)}
              className="flex items-center space-x-2"
            >
              <FileText className="w-4 h-4" />
              <span>Ver Relatório Pré-Consulta</span>
            </Button>
          )}
        </div>
      </main>
    </div>
  );
};

export default ReportViewer;


import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { Input } from '@/components/ui/input';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Search, FileText, User, Video, AlertCircle, RefreshCw } from 'lucide-react';
import { toast } from '@/hooks/use-toast';
import Header from '@/components/Header';
import VideoUpload from '@/components/VideoUpload';
import ReportGenerationProgress from '@/components/ReportGenerationProgress';
import { patientsAPI, Patient, formatRiskLevel, getRiskColor } from '../services/api';
import { useAuth } from '../contexts/AuthContext';

const PatientDashboard: React.FC = () => {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [patients, setPatients] = useState<Patient[]>([]);
  const [selectedPatient, setSelectedPatient] = useState<string | null>(null);
  const [searchTerm, setSearchTerm] = useState<string>('');
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [uploadCompleted, setUploadCompleted] = useState<Record<string, boolean>>({});

  // Early return if user is not available (during logout transitions)
  if (!user) {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <div className="text-center">
          <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600 mx-auto mb-4"></div>
          <p className="text-gray-600">Carregando...</p>
        </div>
      </div>
    );
  }

  // Fetch patients from API
  useEffect(() => {
    const fetchPatients = async () => {
      try {
        setIsLoading(true);
        setError(null);
        const data = await patientsAPI.getAll();
        setPatients(data.patients || []);
      } catch (error: any) {
        console.error('Failed to fetch patients:', error);
        setError('Erro ao carregar pacientes. Verifique sua conexão.');
        setPatients([]); // Ensure patients is always an array
      } finally {
        setIsLoading(false);
      }
    };

    fetchPatients();
  }, []);

  // Safe filtering with null check
  const filteredPatients = (patients || []).filter(patient =>
    patient?.demographics?.full_name?.toLowerCase().includes(searchTerm.toLowerCase()) || false
  );

  const handleViewReport = (patientId: string, reportType: 'pre' | 'final') => {
    navigate(`/relatorio/${patientId}?type=${reportType}`);
  };

  const handleUploadComplete = (patientId: string) => {
    setUploadCompleted(prev => ({ ...prev, [patientId]: true }));
    setSelectedPatient(null);
    
    // Refresh patients data to update report status
    const refreshPatients = async () => {
      try {
        const response = await patientsAPI.getAll();
        setPatients(response.patients);
      } catch (error) {
        console.error('Error refreshing patients:', error);
      }
    };
    refreshPatients();
  };

  const handleRefresh = async () => {
    try {
      setIsLoading(true);
      setError(null);
      const data = await patientsAPI.getAll();
      setPatients(data.patients || []);
      toast({
        title: "Dados atualizados",
        description: "Lista de pacientes atualizada com sucesso",
      });
    } catch (error: any) {
      console.error('Failed to refresh patients:', error);
      setError('Erro ao atualizar pacientes. Verifique sua conexão.');
      setPatients([]);
    } finally {
      setIsLoading(false);
    }
  };

  const getPatientStatus = (patient: Patient) => {
    if (uploadCompleted[patient.patient_id] || patient.has_final_report) {
      return {
        text: 'Relatório HCR-20 Disponível',
        color: 'bg-green-100 text-green-800'
      };
    } else if (patient.has_pre_consultation) {
      return {
        text: 'Aguardando Consulta',
        color: 'bg-yellow-100 text-yellow-800'
      };
    } else {
      return {
        text: 'Primeira Consulta',
        color: 'bg-gray-100 text-gray-800'
      };
    }
  };

  if (isLoading) {
    return (
      <div className="min-h-screen bg-gray-50">
        <Header />
        <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
          <div className="flex items-center justify-center py-12">
            <div className="text-center">
              <RefreshCw className="mx-auto h-12 w-12 text-gray-400 animate-spin mb-4" />
              <p className="text-gray-600">Carregando pacientes...</p>
            </div>
          </div>
        </main>
      </div>
    );
  }

  const selectedPatientData = patients?.find(p => p.patient_id === selectedPatient);

  return (
    <div className="min-h-screen bg-gray-50">
      <Header />
      
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="mb-8">
          <div className="flex justify-between items-center">
            <div>
              <h1 className="text-3xl font-bold text-gray-900 mb-2">Dashboard de Pacientes</h1>
              <p className="text-gray-600">Gerencie e visualize relatórios de avaliação forense</p>
            </div>
            <Button
              variant="outline"
              onClick={handleRefresh}
              className="flex items-center space-x-2"
            >
              <RefreshCw className="w-4 h-4" />
              <span>Atualizar</span>
            </Button>
          </div>
        </div>

        {/* Loading State */}
        {isLoading && (
          <div className="flex items-center justify-center py-12">
            <div className="text-center">
              <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-blue-600 mx-auto mb-4"></div>
              <p className="text-gray-600">Carregando pacientes...</p>
            </div>
          </div>
        )}

        {/* Error State */}
        {error && !isLoading && (
          <div className="bg-red-50 border border-red-200 rounded-lg p-6 mb-6">
            <div className="flex items-center">
              <div className="flex-shrink-0">
                <svg className="h-5 w-5 text-red-400" viewBox="0 0 20 20" fill="currentColor">
                  <path fillRule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clipRule="evenodd" />
                </svg>
              </div>
              <div className="ml-3">
                <h3 className="text-sm font-medium text-red-800">Erro ao carregar dados</h3>
                <p className="text-sm text-red-700 mt-1">{error}</p>
                <button
                  onClick={handleRefresh}
                  className="mt-2 text-sm text-red-600 hover:text-red-500 underline"
                >
                  Tentar novamente
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Content - only show when not loading and no error */}
        {!isLoading && !error && (
          <>
            <div className="mb-6">
              <div className="relative max-w-md">
                <Search className="absolute left-3 top-3 w-4 h-4 text-gray-400" />
                <Input
                  type="text"
                  placeholder="Buscar paciente..."
                  className="pl-10"
                  value={searchTerm}
                  onChange={(e) => setSearchTerm(e.target.value)}
                />
              </div>
            </div>

            {selectedPatient && selectedPatientData ? (
              <div className="space-y-6">
                <div className="flex items-center justify-between">
                  <div>
                    <h2 className="text-xl font-semibold text-gray-900">
                      {selectedPatientData.demographics.full_name}
                    </h2>
                    <p className="text-gray-600">
                      {selectedPatientData.demographics.age} anos • {selectedPatientData.demographics.gender}
                    </p>
                    <div className="mt-2">
                      <span className={`inline-flex px-2 py-1 rounded-full text-xs font-medium ${getRiskColor(selectedPatientData.risk_assessment.violence_risk)}`}>
                        Risco de Violência: {formatRiskLevel(selectedPatientData.risk_assessment.violence_risk)}
                      </span>
                    </div>
                  </div>
                  <Button 
                    variant="outline" 
                    onClick={() => setSelectedPatient(null)}
                  >
                    Voltar aos Pacientes
                  </Button>
                </div>
                
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  {/* Pre-consultation report option */}
                  {selectedPatientData.has_pre_consultation ? (
                    <Card className="cursor-pointer hover:shadow-md transition-shadow">
                      <CardHeader>
                        <CardTitle className="flex items-center space-x-2">
                          <FileText className="w-5 h-5 text-blue-600" />
                          <span>Relatório Pré-Consulta</span>
                        </CardTitle>
                        <CardDescription>
                          Visualizar dados preliminares HCR-20
                        </CardDescription>
                      </CardHeader>
                      <CardContent>
                        <Button 
                          className="w-full"
                          onClick={() => handleViewReport(selectedPatient, 'pre')}
                        >
                          Ver Relatório Preliminar
                        </Button>
                      </CardContent>
                    </Card>
                  ) : (
                    <ReportGenerationProgress
                      patientId={selectedPatient}
                      patientName={selectedPatientData.demographics.full_name}
                      onComplete={() => {
                        // Refresh patients data to update report status
                        const refreshPatients = async () => {
                          try {
                            const response = await patientsAPI.getAll();
                            setPatients(response.patients);
                            toast({
                              title: "Relatório gerado",
                              description: "O relatório pré-consulta foi gerado com sucesso!",
                            });
                          } catch (error) {
                            console.error('Error refreshing patients:', error);
                          }
                        };
                        refreshPatients();
                      }}
                      onViewReport={() => handleViewReport(selectedPatient, 'pre')}
                    />
                  )}
                  
                  {/* Video upload or final report option */}
                  <Card>
                    <CardHeader>
                      <CardTitle className="flex items-center space-x-2">
                        {uploadCompleted[selectedPatient] || selectedPatientData.has_final_report ? (
                          <>
                            <FileText className="w-5 h-5 text-green-600" />
                            <span>Relatório Final HCR-20</span>
                          </>
                        ) : (
                          <>
                            <Video className="w-5 h-5 text-purple-600" />
                            <span>Envio de Consulta</span>
                          </>
                        )}
                      </CardTitle>
                      <CardDescription>
                        {uploadCompleted[selectedPatient] || selectedPatientData.has_final_report
                          ? 'Relatório completo baseado na análise de vídeo'
                          : 'Enviar vídeo da consulta para análise HCR-20'
                        }
                      </CardDescription>
                    </CardHeader>
                    <CardContent>
                      {uploadCompleted[selectedPatient] || selectedPatientData.has_final_report ? (
                        <Button 
                          className="w-full bg-green-600 hover:bg-green-700"
                          onClick={() => handleViewReport(selectedPatient, 'final')}
                        >
                          Ver Relatório Completo
                        </Button>
                      ) : (
                        <VideoUpload 
                          patientId={selectedPatient}
                          onUploadComplete={() => handleUploadComplete(selectedPatient)}
                        />
                      )}
                    </CardContent>
                  </Card>
                </div>
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
                {filteredPatients.map((patient) => {
                  const status = getPatientStatus(patient);
                  return (
                    <Card 
                      key={patient.patient_id}
                      className="cursor-pointer hover:shadow-md transition-shadow"
                      onClick={() => setSelectedPatient(patient.patient_id)}
                    >
                      <CardHeader>
                        <CardTitle className="text-lg">{patient.demographics.full_name}</CardTitle>
                        <CardDescription>
                          Nascimento: {patient.demographics.birth_date} • Idade: {patient.demographics.age} anos
                        </CardDescription>
                      </CardHeader>
                      <CardContent>
                        <div className="space-y-2">
                          <div className="flex items-center justify-between">
                            <span className={`inline-flex px-2 py-1 rounded-full text-xs font-medium ${status.color}`}>
                              {status.text}
                            </span>
                            <span className="text-sm text-gray-500 font-medium">HCR-20</span>
                          </div>
                          <div className="text-xs text-gray-600">
                            {patient.medical_history.primary_diagnosis}
                          </div>
                          <div className={`text-xs px-2 py-1 rounded-full ${getRiskColor(patient.risk_assessment.violence_risk)}`}>
                            Risco: {formatRiskLevel(patient.risk_assessment.violence_risk)}
                          </div>
                        </div>
                      </CardContent>
                    </Card>
                  );
                })}
              </div>
            )}

            {filteredPatients.length === 0 && !isLoading && (
              <div className="text-center py-12">
                {patients.length === 0 ? (
                  <>
                    <AlertCircle className="mx-auto w-12 h-12 text-gray-300 mb-4" />
                    <p className="text-gray-500 mb-2">Nenhum paciente encontrado no sistema</p>
                    <p className="text-sm text-gray-400">Verifique se existem registros de pacientes no backend</p>
                  </>
                ) : (
                  <>
                    <User className="mx-auto w-12 h-12 text-gray-300 mb-4" />
                    <p className="text-gray-500">Nenhum paciente encontrado para "{searchTerm}"</p>
                  </>
                )}
              </div>
            )}
          </>
        )}
      </main>
    </div>
  );
};

export default PatientDashboard;

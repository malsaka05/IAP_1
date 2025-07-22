
import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Input } from '@/components/ui/input';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Search, FileText, User, Video } from 'lucide-react';
import Header from '@/components/Header';
import VideoUpload from '@/components/VideoUpload';

const PatientDashboard = () => {
  const navigate = useNavigate();
  const [searchTerm, setSearchTerm] = useState('');

  const [selectedPatient, setSelectedPatient] = useState<number | null>(null);
  const [uploadCompleted, setUploadCompleted] = useState<{[key: number]: boolean}>({});

  const mockPatients = [
    {
      id: 1,
      name: 'Eduardo Silva Santos',
      birthDate: '15/03/1989',
      lastVisit: '28/06/2025',
      status: 'Aguardando Consulta',
      hasPreConsultation: true,
      consultationCompleted: false
    },
    {
      id: 2,
      name: 'Maria Oliveira Costa',
      birthDate: '22/11/1975',
      lastVisit: '25/06/2025',
      status: 'Relatório HCR-20 Disponível',
      hasPreConsultation: true,
      consultationCompleted: true
    },
    {
      id: 3,
      name: 'João Pedro Almeida',
      birthDate: '08/07/1992',
      lastVisit: '20/06/2025',
      status: 'Primeira Consulta',
      hasPreConsultation: false,
      consultationCompleted: false
    },
  ];

  const filteredPatients = mockPatients.filter(patient =>
    patient.name.toLowerCase().includes(searchTerm.toLowerCase())
  );

  const handleViewReport = (patientId: number, reportType: 'pre' | 'final') => {
    navigate(`/relatorio/${patientId}?type=${reportType}`);
  };

  const handleUploadComplete = (patientId: number) => {
    setUploadCompleted(prev => ({ ...prev, [patientId]: true }));
    setSelectedPatient(null);
  };

  return (
    <div className="min-h-screen bg-gray-50">
      <Header />
      
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="mb-8">
          <h1 className="text-3xl font-bold text-gray-900 mb-2">Dashboard de Pacientes</h1>
          <p className="text-gray-600">Gerencie e visualize relatórios de avaliação forense</p>
        </div>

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

        {selectedPatient ? (
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <h2 className="text-xl font-semibold text-gray-900">
                {mockPatients.find(p => p.id === selectedPatient)?.name}
              </h2>
              <Button 
                variant="outline" 
                onClick={() => setSelectedPatient(null)}
              >
                Voltar aos Pacientes
              </Button>
            </div>
            
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* Pre-consultation report option */}
              {mockPatients.find(p => p.id === selectedPatient)?.hasPreConsultation && (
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
              )}
              
              {/* Video upload or final report option */}
              <Card>
                <CardHeader>
                  <CardTitle className="flex items-center space-x-2">
                    {uploadCompleted[selectedPatient] || mockPatients.find(p => p.id === selectedPatient)?.consultationCompleted ? (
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
                    {uploadCompleted[selectedPatient] || mockPatients.find(p => p.id === selectedPatient)?.consultationCompleted
                      ? 'Relatório completo baseado na análise de vídeo'
                      : 'Enviar vídeo da consulta para análise HCR-20'
                    }
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  {uploadCompleted[selectedPatient] || mockPatients.find(p => p.id === selectedPatient)?.consultationCompleted ? (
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
            {filteredPatients.map((patient) => (
              <Card 
                key={patient.id}
                className="cursor-pointer hover:shadow-md transition-shadow"
                onClick={() => setSelectedPatient(patient.id)}
              >
                <CardHeader>
                  <CardTitle className="text-lg">{patient.name}</CardTitle>
                  <CardDescription>
                    Nascimento: {patient.birthDate} • Última visita: {patient.lastVisit}
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="flex items-center justify-between">
                    <span className={`inline-flex px-2 py-1 rounded-full text-xs font-medium ${
                      patient.consultationCompleted
                        ? 'bg-green-100 text-green-800'
                        : patient.hasPreConsultation
                        ? 'bg-yellow-100 text-yellow-800'
                        : 'bg-gray-100 text-gray-800'
                    }`}>
                      {patient.status}
                    </span>
                    <span className="text-sm text-gray-500 font-medium">HCR-20</span>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        )}

        {filteredPatients.length === 0 && (
          <div className="text-center py-12">
            <User className="mx-auto w-12 h-12 text-gray-300 mb-4" />
            <p className="text-gray-500">Nenhum paciente encontrado</p>
          </div>
        )}
      </main>
    </div>
  );
};

export default PatientDashboard;

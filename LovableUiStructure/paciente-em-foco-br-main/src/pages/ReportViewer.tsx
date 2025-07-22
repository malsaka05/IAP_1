
import React from 'react';
import { useParams, useNavigate } from 'react-router-dom';
import { Button } from '@/components/ui/button';
import { ArrowLeft, Calendar, User, FileText, AlertTriangle } from 'lucide-react';
import Header from '@/components/Header';
import ReportSection from '@/components/ReportSection';

const ReportViewer = () => {
  const { patientId } = useParams();
  const navigate = useNavigate();

  // Mock data baseado na imagem
  const reportData = {
    title: 'RELATÓRIO FINAL - AVALIAÇÃO FORENSE HCR-20',
    patient: 'Eduardo Silva Santos',
    evaluationDate: '28/06/2025 16:34',
    session: 'TESTE_COMPLETO_20250628_163122_PACIENTE_01_20250628_163323',
    system: 'V2RT 0.2 - Relatório Automatizado',
    riskLevel: 'MODERADO',
    items: [
      {
        id: 'H1',
        description: 'Violência prévia',
        evaluation: 'YES',
        justification: 'Histórico de 1 episódio(s) de violência documentado(s)',
        evidences: '[1] [2]',
        color: 'red'
      },
      {
        id: 'H2',
        description: 'Idade no primeiro incidente violento',
        evaluation: 'NO',
        justification: 'Primeiro incidente violento aos 34 anos',
        evidences: '[1] [2]',
        color: 'green'
      },
      {
        id: 'H3',
        description: 'Instabilidade de relacionamentos',
        evaluation: 'YES',
        justification: 'Status atual: União estável (separado). Histórico de instabilidade conjugal.',
        evidences: '',
        color: 'red'
      },
      {
        id: 'H4',
        description: 'Problemas de emprego',
        evaluation: 'YES',
        justification: 'Situação laboral: Motorista de ônibus (afastado). Afastamento por doença mental.',
        evidences: '',
        color: 'red'
      },
      {
        id: 'H5',
        description: 'Problemas com uso de substâncias',
        evaluation: 'YES',
        justification: 'Diagnósticos de dependência: 3. Uso atual confirmado na consulta.',
        evidences: '[1] [2]',
        color: 'red'
      }
    ]
  };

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

        <div className="bg-white rounded-lg shadow-sm border p-8">
          {/* Header do Relatório */}
          <div className="border-b pb-6 mb-8">
            <h1 className="text-2xl font-bold text-gray-900 mb-4">
              {reportData.title}
            </h1>
            
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
              <div className="space-y-2">
                <div className="flex items-center">
                  <User className="w-4 h-4 mr-2 text-gray-500" />
                  <span className="font-medium">Paciente:</span>
                  <span className="ml-2">{reportData.patient}</span>
                </div>
                <div className="flex items-center">
                  <Calendar className="w-4 h-4 mr-2 text-gray-500" />
                  <span className="font-medium">Data da Avaliação:</span>
                  <span className="ml-2">{reportData.evaluationDate}</span>
                </div>
              </div>
              <div className="space-y-2">
                <div>
                  <span className="font-medium">Sessão:</span>
                  <span className="ml-2 text-xs text-gray-600">{reportData.session}</span>
                </div>
                <div>
                  <span className="font-medium">Sistema:</span>
                  <span className="ml-2">{reportData.system}</span>
                </div>
              </div>
            </div>
          </div>

          {/* Resumo Executivo */}
          <div className="mb-8">
            <h2 className="text-xl font-bold text-gray-900 mb-4">RESUMO EXECUTIVO</h2>
            
            <div className="mb-6">
              <h3 className="text-lg font-semibold text-gray-800 mb-3">AVALIAÇÃO HCR-20</h3>
              <div className="flex items-center">
                <AlertTriangle className="w-5 h-5 mr-2 text-orange-500" />
                <span className="font-medium">Risco Geral:</span>
                <span className="ml-2 px-3 py-1 bg-orange-100 text-orange-800 rounded-full text-sm font-medium">
                  {reportData.riskLevel}
                </span>
              </div>
            </div>
          </div>

          {/* Itens Históricos */}
          <div>
            <h3 className="text-lg font-semibold text-gray-800 mb-4">Itens Históricos (H)</h3>
            
            <div className="overflow-x-auto">
              <table className="w-full border-collapse border border-gray-300">
                <thead>
                  <tr className="bg-gray-50">
                    <th className="border border-gray-300 px-4 py-3 text-left font-medium text-gray-900">Item</th>
                    <th className="border border-gray-300 px-4 py-3 text-left font-medium text-gray-900">Descrição</th>
                    <th className="border border-gray-300 px-4 py-3 text-left font-medium text-gray-900">Avaliação</th>
                    <th className="border border-gray-300 px-4 py-3 text-left font-medium text-gray-900">Justificativa</th>
                    <th className="border border-gray-300 px-4 py-3 text-left font-medium text-gray-900">Evidências</th>
                  </tr>
                </thead>
                <tbody>
                  {reportData.items.map((item) => (
                    <tr key={item.id} className={item.color === 'red' ? 'bg-red-50' : 'bg-green-50'}>
                      <td className="border border-gray-300 px-4 py-3 font-medium">{item.id}</td>
                      <td className="border border-gray-300 px-4 py-3">{item.description}</td>
                      <td className="border border-gray-300 px-4 py-3">
                        <span className={`px-2 py-1 rounded text-sm font-medium ${
                          item.evaluation === 'YES' 
                            ? 'bg-red-100 text-red-800' 
                            : 'bg-green-100 text-green-800'
                        }`}>
                          {item.evaluation}
                        </span>
                      </td>
                      <td className="border border-gray-300 px-4 py-3 text-sm">{item.justification}</td>
                      <td className="border border-gray-300 px-4 py-3 text-sm text-blue-600">{item.evidences}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
};

export default ReportViewer;

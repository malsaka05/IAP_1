# V2RT 0.2 - Sistema de Relatórios Finais HCR-20

## Visão Geral
O Sistema de Relatórios Finais foi implementado com sucesso para auxiliar médicos na avaliação HCR-20 (Historical Clinical Risk Management-20) para psiquiatria forense. O sistema combina dados de pré-consulta com transcrições de consultas para gerar relatórios abrangentes baseados em evidências.

## Funcionalidades Implementadas

### 1. Geração de Relatórios Finais HCR-20
- **Avaliação completa HCR-20** com 20 itens estruturados:
  - 10 Itens Históricos (H1-H10)
  - 5 Itens Clínicos (C1-C5)  
  - 5 Itens de Manejo de Risco (R1-R5)

### 2. Sistema de Evidências Hyperlinked
- **Referências de evidência** com hyperlinks clicáveis
- **Identificação automática** de evidências relevantes
- **Metadados de confiança** (confidence scores)
- **Integração de múltiplas fontes**:
  - Registros médicos pré-consulta
  - Transcrições de consulta
  - Dados legais e histórico criminal

### 3. Workflow Completo Automatizado
```bash
# Workflow completo: da transcrição ao relatório final
python main.py finalreport workflow ./data/test_transcription_output --patient-id EDUARDO_DEMO
```

**Etapas do workflow:**
1. **Criação do registro do paciente** a partir do template Eduardo
2. **Geração do relatório pré-consulta** com dados estruturados
3. **Carregamento da transcrição** da consulta video
4. **Integração com LightRAG** (quando disponível)
5. **Geração do relatório final HCR-20** com evidências

### 4. Outputs Gerados

#### Relatório HTML Interativo
- **Interface visual moderna** com CSS responsivo
- **Tabelas estruturadas** para cada categoria HCR-20
- **Links de evidência clicáveis** que direcionam para seções específicas
- **Codificação por cores** para avaliações (YES/NO/MAYBE/OMIT)
- **Seção de referências** detalhada com metadados

#### Relatório JSON Estruturado
- **Dados completos** em formato programático
- **Metadados de sessão** e identificadores únicos
- **Estrutura hierárquica** para fácil processamento
- **Integração com sistemas** existentes

## Estrutura HCR-20 Implementada

### Itens Históricos (H)
| Item | Descrição | Avaliação Baseada Em |
|------|-----------|---------------------|
| H1 | Violência prévia | Histórico criminal, episódios documentados |
| H2 | Idade no primeiro incidente | Análise temporal dos eventos |
| H3 | Instabilidade de relacionamentos | Status matrimonial e histórico |
| H4 | Problemas de emprego | Situação laboral atual e histórico |
| H5 | Problemas com substâncias | Diagnósticos de dependência |
| H6 | Doença mental maior | Diagnósticos psiquiátricos primários |
| H7 | Psicopatia | Avaliação clínica específica |
| H8 | Inadaptação escolar precoce | Histórico educacional |
| H9 | Transtorno de personalidade | Diagnósticos secundários |
| H10 | Supervisão anterior falhou | Compliance com ordens judiciais |

### Itens Clínicos (C)
| Item | Descrição | Avaliação Baseada Em |
|------|-----------|---------------------|
| C1 | Falta de insight | Percepção sobre a doença |
| C2 | Atitudes negativas | Cooperação com tratamento |
| C3 | Sintomas ativos | Presença de sintomas psicóticos |
| C4 | Impulsividade | Controle comportamental |
| C5 | Não responsivo ao tratamento | Eficácia terapêutica |

### Itens de Manejo de Risco (R)
| Item | Descrição | Avaliação Baseada Em |
|------|-----------|---------------------|
| R1 | Planos sem viabilidade | Realismo dos objetivos |
| R2 | Exposição a desestabilizadores | Fatores de risco ambientais |
| R3 | Falta de apoio pessoal | Suporte social disponível |
| R4 | Não conformidade com remediação | Aderência ao tratamento |
| R5 | Estresse | Fatores estressantes presentes |

## Exemplo de Avaliação Gerada

### Caso Eduardo Silva Santos
**Risco Geral:** MODERATE

**Fatores de Risco Identificados:**
- ✅ H1: Violência prévia (agressão à mãe em 2015)
- ✅ H5: Uso de substâncias (cannabis diária, álcool)
- ✅ C3: Sintomas psicóticos ativos (vozes persistentes)
- ✅ R2: Exposição a desestabilizadores (substâncias)
- ✅ R5: Estresse (desemprego, dependência financeira)

**Fatores Protetivos:**
- ❌ C1: Insight adequado (reconhece problema)
- ❌ C2: Atitudes positivas (boa aderência)
- ❌ R3: Apoio social presente (mãe cuidadora)
- ❌ R4: Boa compliance (medicação regular)

## Comandos Disponíveis

### Geração Individual
```bash
# Gerar relatório final para paciente específico
python main.py finalreport generate patient.json transcript.txt
python main.py finalreport generate patient.json transcript.txt --output-dir ./reports
```

### Workflow Completo
```bash
# Workflow automatizado completo
python main.py finalreport workflow ./transcript_directory
python main.py finalreport workflow ./transcript_directory --patient-id CUSTOM_ID
```

### Modo Interativo
```bash
# Chat interativo com dados do relatório
python main.py interactive
:finalreport  # Para ajuda específica
```

## Integração com LightRAG

O sistema está integrado com o pipeline LightRAG para:
- **Embedding de dados** do paciente
- **Consultas contextuais** sobre fatores de risco
- **Análise semântica** de transcrições
- **Geração de recomendações** baseadas em evidências

## Estrutura de Evidências

Cada avaliação HCR-20 inclui referências detalhadas:

```html
<a href="#evidence_legal_charge_0" class="evidence-link">[1]</a>
```

Direcionando para:

```html
<div id="evidence_legal_charge_0" class="hcr20-item">
    <strong>ID:</strong> legal_charge_0
    <strong>Fonte:</strong> pre_consultation (patient_record.json)
    <strong>Conteúdo:</strong> Acusação: Lesão corporal dolosa contra ascendente
    <strong>Timestamp:</strong> 2015-03-15
    <strong>Confiança:</strong> 1.00 | <strong>Relevância:</strong> 0.90
</div>
```

## Benefícios para o Médico

1. **Decisões Baseadas em Evidências**: Cada avaliação HCR-20 tem links diretos para evidências
2. **Rastreabilidade Completa**: Fonte e timestamp de cada evidência
3. **Interface Intuitiva**: HTML com navegação fácil e visual clara
4. **Integração Workflow**: Processo automatizado da consulta ao relatório
5. **Compliance Legal**: Estrutura padronizada para documentação forense
6. **Análise de Risco Estruturada**: Categorização clara de fatores de risco

## Próximos Passos Sugeridos

1. **Chat Interativo**: Usar o modo interativo para fazer perguntas sobre o relatório
2. **Validação Clínica**: Revisar avaliações com evidências linkadas
3. **Integração Jurídica**: Usar relatórios para documentação legal
4. **Acompanhamento**: Repetir avaliações para monitorar mudanças

## Arquivos de Exemplo Gerados

```
data/workflow_output/
├── patient_EDUARDO_DEMO.json                     # Registro do paciente
├── pre_consultation_EDUARDO_DEMO_20250624.md     # Relatório pré-consulta
├── final_report_EDUARDO_DEMO_20250624.json       # Dados estruturados
└── final_report_EDUARDO_DEMO_20250624.html       # Relatório visual
```

O sistema está totalmente operacional e pronto para uso clínico em avaliações forenses! 
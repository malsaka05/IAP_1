#!/usr/bin/env python3
"""
Build Pre-populated Forensic RAG Pipeline with PubMed Medical Knowledge
This script creates a complete forensic psychiatry RAG system with:
1. PubMed medical literature (English)
2. Brazilian Portuguese query support 
3. Native Ollama integration
4. Forensic psychiatry specialization
"""

import sys
import asyncio
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

# Add project root to path (we're in src/core/)
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

class ForensicRAGBuilder:
    """Builder for pre-populated forensic RAG system with PubMed integration"""
    
    def __init__(self, 
                 working_dir: str = "./data/lightrag/prepopulated_forensic",
                 llm_model: str = "gemma3:27b",
                 embedding_model: str = "nomic-embed-text"):
        """
        Initialize the forensic RAG builder.
        
        Args:
            working_dir: Directory for the complete RAG system
            llm_model: Ollama LLM model
            embedding_model: Ollama embedding model
        """
        self.working_dir = Path(working_dir)
        self.working_dir.mkdir(parents=True, exist_ok=True)
        
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        
        # Medical topics specifically for forensic psychiatry
        self.forensic_medical_topics = [
            # English topics (better PubMed coverage)
            "forensic psychiatry assessment",
            "mental health risk assessment", 
            "HCR-20 risk assessment",
            "psychiatric evaluation methods",
            "violence risk prediction",
            "mental illness and violence",
            "forensic psychology evaluation",
            "psychiatric disorders assessment",
            "psychopathy assessment",
            "antisocial personality disorder",
            "competency evaluation",
            "criminal responsibility evaluation",
            "violence risk factors",
            "structured professional judgment",
            "PCL-R psychopathy checklist",
            "VRAG violence risk appraisal",
            "psychiatric hospitalization",
            "forensic mental health",
            # Additional specific topics
            "malingering assessment",
            "fitness to stand trial",
            "not guilty by reason of insanity",
            "civil commitment",
            "dangerousness assessment"
        ]
        
        # Brazilian context documents to add
        self.brazilian_context = [
            """
            SISTEMA JUDICIÁRIO BRASILEIRO - PSIQUIATRIA FORENSE
            
            Marco Legal:
            O sistema de psiquiatria forense no Brasil é regulamentado por múltiplas instâncias:
            
            1. Conselho Federal de Medicina (CFM)
            - Resolução CFM nº 1.958/2010: Normas técnicas para perícia psiquiátrica
            - Código de Ética Médica: Princípios para avaliação pericial
            
            2. Código de Processo Penal (CPP)
            - Art. 149-153: Exame de sanidade mental
            - Art. 26: Inimputabilidade por doença mental
            
            3. Associação Brasileira de Psiquiatria (ABP)
            - Diretrizes para avaliação de risco
            - Protocolos de perícia psiquiátrica
            
            Instrumentos Reconhecidos:
            - HCR-20 (adaptação brasileira)
            - PCL-R (versão portuguesa)
            - MMPI-2 (adaptação brasileira)
            - Escalas de avaliação de risco validadas
            """,
            """
            PERÍCIA PSIQUIÁTRICA NO BRASIL - PROCEDIMENTOS
            
            Etapas da Perícia Psiquiátrica:
            
            1. Análise Processual
            - Estudo dos autos do processo
            - Análise de laudos médicos anteriores
            - Revisão de prontuários hospitalares
            
            2. Anamnese Psiquiátrica
            - História clínica detalhada
            - Antecedentes familiares
            - Uso de substâncias
            - Histórico de tratamentos
            
            3. Exame do Estado Mental
            - Aparência e comportamento
            - Humor e afeto
            - Pensamento e percepção
            - Cognição e insight
            
            4. Avaliação de Risco
            - Instrumentos estruturados
            - Fatores de risco dinâmicos
            - Fatores de proteção
            - Recomendações de manejo
            
            5. Elaboração do Laudo
            - Quesitos do magistrado
            - Conclusões técnicas
            - Recomendações terapêuticas
            """,
            """
            IMPUTABILIDADE PENAL NO BRASIL
            
            Critério Biopsicológico (Art. 26, CP):
            
            Elementos Necessários:
            1. Elemento Biológico: Presença de doença mental ou desenvolvimento mental incompleto/retardado
            2. Elemento Psicológico: Incapacidade de entender o caráter ilícito do fato ou determinar-se conforme esse entendimento
            
            Graus de Imputabilidade:
            - Inimputabilidade: Ausência total de responsabilidade penal
            - Imputabilidade Diminuída: Redução da pena (§único, Art. 26)
            - Imputabilidade Plena: Responsabilidade penal integral
            
            Medidas de Segurança:
            - Internação em hospital de custódia
            - Tratamento ambulatorial
            - Prazo indeterminado com reavaliação periódica
            
            Jurisprudência Relevante:
            - STF: Necessidade de laudo pericial
            - STJ: Impossibilidade de presunção de inimputabilidade
            - Tribunais: Critérios para reavaliação
            """
        ]
        
        self.stats = {
            "build_start": None,
            "build_end": None,
            "pubmed_articles": 0,
            "brazilian_docs": 0,
            "total_documents": 0,
            "topics_processed": 0,
            "build_status": "not_started"
        }

    async def build_complete_system(self, articles_per_topic: int = 10) -> Dict[str, Any]:
        """
        Build the complete pre-populated forensic RAG system.
        
        Args:
            articles_per_topic: Number of PubMed articles per topic
            
        Returns:
            Build summary and statistics
        """
        print("🏗️ Building Complete Pre-populated Forensic RAG System")
        print("=" * 60)
        
        self.stats["build_start"] = datetime.now().isoformat()
        self.stats["build_status"] = "in_progress"
        
        try:
            # Step 1: Initialize the forensic RAG pipeline
            print("\n1️⃣ Initializing Forensic RAG Pipeline...")
            from lightrag_integration.forensic_rag_pipeline import ForensicRAGPipeline
            
            self.forensic_pipeline = ForensicRAGPipeline(
                working_dir=str(self.working_dir),
                llm_model=self.llm_model,
                embedding_model=self.embedding_model,
                enable_patient_instances=False  # Focus on general knowledge first
            )
            
            await self.forensic_pipeline.initialize_async()
            print("✅ Forensic RAG Pipeline initialized")
            
            # Step 2: Fetch and populate PubMed medical literature
            print("\n2️⃣ Fetching PubMed Medical Literature...")
            await self._populate_pubmed_knowledge(articles_per_topic)
            
            # Step 3: Add Brazilian legal/medical context
            print("\n3️⃣ Adding Brazilian Legal and Medical Context...")
            await self._add_brazilian_context()
            
            # Step 4: Test the system with Portuguese queries
            print("\n4️⃣ Testing System with Portuguese Queries...")
            await self._test_portuguese_queries()
            
            # Step 5: Generate build summary
            print("\n5️⃣ Generating Build Summary...")
            build_summary = await self._generate_build_summary()
            
            self.stats["build_end"] = datetime.now().isoformat()
            self.stats["build_status"] = "completed"
            
            print("\n🎉 Pre-populated Forensic RAG System Build Complete!")
            return build_summary
            
        except Exception as e:
            self.stats["build_status"] = "failed"
            self.stats["error"] = str(e)
            print(f"❌ Build failed: {e}")
            raise

    async def _populate_pubmed_knowledge(self, articles_per_topic: int) -> None:
        """Populate the RAG system with PubMed medical literature"""
        from src.lightrag_integration.medical_knowledge_pipeline import MedicalKnowledgePipeline
        
        # Create medical knowledge pipeline
        medical_pipeline = MedicalKnowledgePipeline(
            working_dir=str(self.working_dir / "temp_medical"),
            llm_model=self.llm_model,
            embedding_model=self.embedding_model
        )
        
        # Fetch PubMed articles
        all_articles = []
        topics_processed = 0
        
        for topic in self.forensic_medical_topics:
            print(f"   📚 Fetching: {topic}")
            articles = medical_pipeline.fetch_pubmed_articles(topic, max_results=articles_per_topic)
            
            if articles:
                topics_processed += 1
                for article in articles:
                    # Format for forensic context
                    formatted_content = (
                        f"LITERATURA MÉDICA INTERNACIONAL\n"
                        f"Área: Psiquiatria Forense\n"
                        f"Tópico: {topic}\n\n"
                        f"Título: {article['title']}\n"
                        f"PMID: {article['pmid']}\n"
                        f"Ano: {article['publication_year']}\n\n"
                        f"Resumo:\n{article['abstract']}\n\n"
                        f"Fonte: PubMed/MEDLINE\n"
                        f"Categoria: Evidência Científica Internacional\n"
                        f"Relevância: Psiquiatria Forense, Avaliação de Risco, Perícia Médica"
                    )
                    all_articles.append(formatted_content)
            
            # Respect PubMed API limits
            await asyncio.sleep(1)
        
        # Insert articles into forensic RAG system
        if all_articles:
            print(f"   📊 Inserting {len(all_articles)} articles into forensic RAG...")
            
            # Insert in batches
            batch_size = 5
            for i in range(0, len(all_articles), batch_size):
                batch = all_articles[i:i + batch_size]
                await self.forensic_pipeline.add_documents(batch)
                print(f"      ✅ Inserted batch {i//batch_size + 1}/{(len(all_articles)-1)//batch_size + 1}")
        
        self.stats["pubmed_articles"] = len(all_articles)
        self.stats["topics_processed"] = topics_processed
        print(f"✅ PubMed knowledge populated: {len(all_articles)} articles from {topics_processed} topics")

    async def _add_brazilian_context(self) -> None:
        """Add Brazilian legal and medical context documents"""
        print("   📋 Adding Brazilian legal and medical context...")
        
        formatted_docs = []
        for i, doc in enumerate(self.brazilian_context, 1):
            formatted_doc = (
                f"CONTEXTO BRASILEIRO - PSIQUIATRIA FORENSE\n"
                f"Documento: {i}\n"
                f"Jurisdição: Brasil\n"
                f"Área: Medicina Legal e Psiquiatria Forense\n\n"
                f"{doc.strip()}\n\n"
                f"Fonte: Legislação e Diretrizes Brasileiras\n"
                f"Categoria: Marco Legal Nacional\n"
                f"Aplicabilidade: Sistema Judiciário Brasileiro"
            )
            formatted_docs.append(formatted_doc)
        
        # Add to forensic RAG
        await self.forensic_pipeline.add_documents(formatted_docs)
        
        self.stats["brazilian_docs"] = len(formatted_docs)
        print(f"✅ Brazilian context added: {len(formatted_docs)} documents")

    async def _test_portuguese_queries(self) -> List[Dict[str, Any]]:
        """Test the system with Brazilian Portuguese queries"""
        test_queries = [
            "Quais são os principais instrumentos de avaliação de risco em psiquiatria forense?",
            "Como funciona o HCR-20 na avaliação de risco de violência?",
            "Qual é o marco legal para perícia psiquiátrica no Brasil?",
            "Como avaliar a imputabilidade penal segundo o Código Penal brasileiro?",
            "Quais são os critérios do CFM para perícia psiquiátrica?",
            "O que são medidas de segurança no sistema penal brasileiro?",
            "Como diagnosticar transtorno de personalidade antisocial em contexto forense?"
        ]
        
        test_results = []
        
        for i, query in enumerate(test_queries, 1):
            print(f"   🔍 Teste {i}: {query[:50]}...")
            
            try:
                # Test with hybrid retrieval (fix parameter issue)
                response = await self.forensic_pipeline.query_hybrid_retrieval(query)
                
                result = {
                    "query": query,
                    "response_length": len(response) if response else 0,
                    "success": bool(response and len(response) > 50),
                    "preview": response[:200] + "..." if response and len(response) > 200 else response
                }
                test_results.append(result)
                
                if result["success"]:
                    print(f"      ✅ Response: {result['response_length']} chars")
                else:
                    print(f"      ❌ Failed or insufficient response")
                    
            except Exception as e:
                print(f"      ❌ Error: {e}")
                test_results.append({
                    "query": query,
                    "success": False,
                    "error": str(e)
                })
        
        successful_queries = sum(1 for r in test_results if r.get("success", False))
        print(f"✅ Portuguese query testing: {successful_queries}/{len(test_queries)} successful")
        
        return test_results

    async def _generate_build_summary(self) -> Dict[str, Any]:
        """Generate comprehensive build summary"""
        # Get pipeline statistics
        pipeline_stats = self.forensic_pipeline.get_pipeline_stats()
        
        # Calculate totals
        self.stats["total_documents"] = self.stats["pubmed_articles"] + self.stats["brazilian_docs"]
        
        # Create comprehensive summary
        summary = {
            "build_info": {
                "timestamp": datetime.now().isoformat(),
                "working_directory": str(self.working_dir),
                "llm_model": self.llm_model,
                "embedding_model": self.embedding_model
            },
            "content_summary": {
                "pubmed_articles": self.stats["pubmed_articles"],
                "brazilian_context_docs": self.stats["brazilian_docs"],
                "total_documents": self.stats["total_documents"],
                "medical_topics_processed": self.stats["topics_processed"]
            },
            "system_capabilities": {
                "languages": ["Portuguese (Brazilian)", "English"],
                "domain": "Forensic Psychiatry",
                "query_modes": ["naive", "local", "global", "hybrid"],
                "native_ollama": True
            },
            "pipeline_stats": pipeline_stats,
            "build_stats": self.stats
        }
        
        # Custom JSON serializer for datetime and other objects
        def json_serializer(obj):
            if isinstance(obj, datetime):
                return obj.isoformat()
            elif hasattr(obj, '__dict__'):
                return str(obj)
            else:
                return str(obj)
        
        # Save summary to file
        summary_file = self.working_dir / "build_summary.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, default=json_serializer)
        
        print(f"📊 Build summary saved to: {summary_file}")
        
        return summary

async def main():
    """Main build process"""
    print("🚀 Starting Pre-populated Forensic RAG Build Process")
    print("=" * 60)
    
    # Configuration
    config = {
        "working_dir": "./data/lightrag/prepopulated_forensic",
        "llm_model": "gemma3:27b", 
        "embedding_model": "nomic-embed-text",
        "articles_per_topic": 5  # Reduced for faster testing
    }
    
    print("⚙️ Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")
    
    try:
        # Build the system
        builder = ForensicRAGBuilder(
            working_dir=config["working_dir"],
            llm_model=config["llm_model"],
            embedding_model=config["embedding_model"]
        )
        
        summary = await builder.build_complete_system(
            articles_per_topic=config["articles_per_topic"]
        )
        
        print("\n📋 BUILD SUMMARY:")
        print("=" * 40)
        print(f"📚 Total Documents: {summary['content_summary']['total_documents']}")
        print(f"🌐 PubMed Articles: {summary['content_summary']['pubmed_articles']}")
        print(f"🇧🇷 Brazilian Docs: {summary['content_summary']['brazilian_context_docs']}")
        print(f"🎯 Topics Processed: {summary['content_summary']['medical_topics_processed']}")
        print(f"💻 System: {summary['system_capabilities']['domain']}")
        print(f"🗣️ Languages: {', '.join(summary['system_capabilities']['languages'])}")
        
        print("\n🎉 SUCCESS: Pre-populated Forensic RAG system ready for use!")
        print(f"📁 Location: {summary['build_info']['working_directory']}")
        
        print("\n💡 Usage Instructions:")
        print("1. Import the ForensicRAGPipeline")
        print("2. Load from the working directory")
        print("3. Query in Portuguese or English")
        print("4. Use all 4 retrieval modes (naive, local, global, hybrid)")
        
        return True
        
    except Exception as e:
        print(f"\n❌ BUILD FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    
    if success:
        print("\n✅ Pre-populated Forensic RAG build: COMPLETED SUCCESSFULLY")
    else:
        print("\n❌ Pre-populated Forensic RAG build: FAILED") 
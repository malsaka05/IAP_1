#!/usr/bin/env python3
"""
Medical Knowledge Pipeline for Pre-populating LightRAG with PubMed Data
Specialized for Brazilian Portuguese forensic psychiatry
"""

import asyncio
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import json
import requests
from xml.etree import ElementTree

from lightrag import LightRAG, QueryParam
from lightrag.llm.ollama import ollama_model_complete, ollama_embed
from lightrag.utils import EmbeddingFunc

# Import our custom BioBERT embedding
import sys
sys.path.append(str(Path(__file__).parent.parent.parent / "transcriptioncode"))
from biobert_embedding import biobert_embedding_function

logger = logging.getLogger(__name__)

class MedicalKnowledgePipeline:
    """
    Pipeline for building and managing the general medical knowledge LightRAG instance.
    Pre-populated with PubMed research data for forensic psychiatry context.
    """
    
    def __init__(self, 
                 working_dir: str = "./data/lightrag/medical_knowledge",
                 llm_model: str = "gemma3:27b",
                 embedding_model: str = "nomic-embed-text"):
        """
        Initialize the medical knowledge pipeline with native Ollama integration.
        
        Args:
            working_dir: Directory for LightRAG storage
            llm_model: Ollama LLM model for text generation
            embedding_model: Ollama embedding model
        """
        self.working_dir = Path(working_dir)
        self.working_dir.mkdir(parents=True, exist_ok=True)
        
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        
        # Enhanced Brazilian Portuguese medical topics for PubMed
        self.medical_topics = [
            "forensic psychiatry assessment",
            "mental health risk assessment", 
            "HCR-20 risk assessment",
            "psychiatric evaluation methods",
            "violence risk prediction",
            "mental illness and violence",
            "forensic psychology evaluation",
            "psychiatric disorders assessment",
            "mental health screening tools",
            "psychological evaluation techniques",
            "psychiatric diagnosis criteria",
            "mental health treatment protocols",
            "forensic mental health evaluation",
            "risk assessment instruments",
            "psychiatric emergency evaluation",
            # Additional Brazilian-focused terms
            "avaliação psiquiátrica forense",
            "perícia psiquiátrica", 
            "transtornos mentais e violência",
            "avaliação de risco de violência",
            "instrumentos de avaliação psiquiátrica",
            "psiquiatria forense Brasil",
            "exame pericial psiquiátrico",
            "capacidade civil psiquiátrica",
            "imputabilidade penal",
            "transtornos de personalidade antisocial",
            "psicopatia e violência",
            "esquizofrenia e agressividade"
        ]
        
        self.rag_instance = None
        
    async def initialize_rag(self) -> LightRAG:
        """Initialize LightRAG instance with native Ollama integration."""
        try:
            # Native LightRAG embedding function
            async def embedding_func(texts: list[str]) -> list[list[float]]:
                result = await ollama_embed(texts, embed_model=self.embedding_model)
                # Convert numpy arrays to lists if needed
                if hasattr(result, 'tolist'):
                    return result.tolist()
                return result
            
            # Native LightRAG LLM function with Portuguese medical context
            async def llm_model_func(
                prompt, 
                system_prompt=None, 
                history_messages=[], 
                **kwargs
            ) -> str:
                # Enhanced system prompt for Brazilian Portuguese medical context
                enhanced_system_prompt = (
                    "Você é um assistente especializado em psiquiatria forense brasileira. "
                    "Responda sempre em português brasileiro. Use terminologia médica precisa "
                    "conforme as diretrizes do Conselho Federal de Medicina (CFM) e da "
                    "Associação Brasileira de Psiquiatria (ABP). "
                    "Quando apropriado, cite evidências científicas da literatura médica internacional. "
                    "Mantenha o foco em avaliação de risco, perícia psiquiátrica e medicina legal."
                )
                
                if system_prompt:
                    enhanced_system_prompt = f"{enhanced_system_prompt}\n\n{system_prompt}"
                
                return await ollama_model_complete(
                    prompt,
                    system_prompt=enhanced_system_prompt,
                    history_messages=history_messages,
                    model=self.llm_model,
                    **kwargs
                )
            
            # Initialize LightRAG with native Ollama integration
            self.rag_instance = LightRAG(
                working_dir=str(self.working_dir),
                llm_model_func=llm_model_func,
                llm_model_name=self.llm_model,
                embedding_func=EmbeddingFunc(
                    embedding_dim=768,  # nomic-embed-text dimension
                    max_token_size=8192,
                    func=embedding_func
                ),
                # Optimized for medical/legal documents
                chunk_token_size=1200,
                chunk_overlap_token_size=100,
                entity_extract_max_gleaning=2,
                summary_to_max_tokens=500,
                # Portuguese language optimization
                addon_params={
                    "language": "Portuguese",
                    "entity_types": ["person", "organization", "location", "medical_condition", 
                                   "medication", "diagnostic_instrument", "legal_concept", 
                                   "psychiatric_disorder", "risk_factor", "treatment_protocol"],
                    "domain": "forensic_psychiatry"
                }
            )
            
            # Initialize LightRAG storage
            await self.rag_instance.initialize_storages()
            
            logger.info("LightRAG medical knowledge instance initialized with native Ollama integration")
            return self.rag_instance
            
        except Exception as e:
            logger.error(f"Failed to initialize LightRAG: {e}")
            raise
    
    def fetch_pubmed_articles(self, query: str, max_results: int = 20) -> List[Dict[str, str]]:
        """
        Fetch PubMed articles for a given medical topic.
        
        Args:
            query: Medical topic to search
            max_results: Maximum number of articles to fetch
            
        Returns:
            List of articles with title, abstract, and metadata
        """
        try:
            # Step 1: Search PubMed
            search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
            search_params = {
                "db": "pubmed",
                "term": f"{query} AND review[Publication Type]",  # Focus on review articles
                "retmax": max_results,
                "retmode": "json",
                "sort": "relevance"
            }
            
            search_resp = requests.get(search_url, params=search_params, timeout=30)
            search_resp.raise_for_status()
            
            id_list = search_resp.json()["esearchresult"]["idlist"]
            
            if not id_list:
                logger.warning(f"No PubMed results found for query: {query}")
                return []
            
            # Step 2: Fetch article details
            fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            fetch_params = {
                "db": "pubmed",
                "id": ",".join(id_list[:max_results]),
                "retmode": "xml"
            }
            
            fetch_resp = requests.get(fetch_url, params=fetch_params, timeout=60)
            fetch_resp.raise_for_status()
            
            root = ElementTree.fromstring(fetch_resp.content)
            
            articles = []
            for article in root.findall(".//PubmedArticle"):
                pmid = article.findtext(".//PMID")
                title = article.findtext(".//ArticleTitle")
                abstract = article.findtext(".//Abstract/AbstractText")
                
                # Get publication year
                pub_year = article.findtext(".//PubDate/Year")
                
                if title and abstract:
                    articles.append({
                        "pmid": pmid,
                        "title": title,
                        "abstract": abstract,
                        "publication_year": pub_year or "Unknown",
                        "topic": query
                    })
            
            logger.info(f"Fetched {len(articles)} articles for topic: {query}")
            return articles
            
        except Exception as e:
            logger.error(f"Error fetching PubMed data for {query}: {e}")
            return []
    
    async def populate_with_pubmed_data(self, 
                                      topics: Optional[List[str]] = None,
                                      articles_per_topic: int = 15) -> Dict[str, Any]:
        """
        Pre-populate LightRAG with PubMed medical research data.
        
        Args:
            topics: List of medical topics (uses default if None)
            articles_per_topic: Number of articles per topic
            
        Returns:
            Summary of populated data
        """
        if not self.rag_instance:
            await self.initialize_rag()
        
        topics = topics or self.medical_topics
        
        all_documents = []
        topic_summaries = {}
        
        for topic in topics:
            logger.info(f"Fetching PubMed data for topic: {topic}")
            
            articles = self.fetch_pubmed_articles(topic, articles_per_topic)
            
            if articles:
                for article in articles:
                    # Format article for RAG ingestion
                    formatted_content = (
                        f"Tópico: {topic}\n"
                        f"Título: {article['title']}\n"
                        f"PMID: {article['pmid']}\n"
                        f"Ano de Publicação: {article['publication_year']}\n\n"
                        f"Resumo:\n{article['abstract']}\n\n"
                        f"Fonte: PubMed - Pesquisa Médica Internacional\n"
                        f"Categoria: Literatura Médica Científica"
                    )
                    
                    all_documents.append(formatted_content)
                
                topic_summaries[topic] = {
                    "articles_found": len(articles),
                    "sample_titles": [a["title"][:100] + "..." for a in articles[:3]]
                }
            else:
                topic_summaries[topic] = {"articles_found": 0, "sample_titles": []}
            
            # Add delay to respect PubMed API limits
            await asyncio.sleep(1)
        
        # Insert all documents into LightRAG
        if all_documents:
            logger.info(f"Inserting {len(all_documents)} medical articles into LightRAG...")
            
            # Insert in batches to manage memory
            batch_size = 10
            for i in range(0, len(all_documents), batch_size):
                batch = all_documents[i:i + batch_size]
                await self.rag_instance.ainsert(batch)
                logger.info(f"Inserted batch {i//batch_size + 1}/{(len(all_documents)-1)//batch_size + 1}")
        
        summary = {
            "total_documents_inserted": len(all_documents),
            "topics_processed": len(topics),
            "topic_summaries": topic_summaries,
            "rag_working_directory": str(self.working_dir)
        }
        
        # Save summary for reference
        summary_path = self.working_dir / "population_summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Medical knowledge pipeline population complete: {summary}")
        return summary
    
    async def query_medical_knowledge(self, 
                                    query: str, 
                                    mode: str = "hybrid") -> str:
        """
        Query the medical knowledge base.
        
        Args:
            query: Medical question in Portuguese
            mode: LightRAG query mode ('naive', 'local', 'global', 'hybrid')
            
        Returns:
            Medical knowledge response in Portuguese
        """
        if not self.rag_instance:
            await self.initialize_rag()
        
        try:
            response = await self.rag_instance.aquery(
                query,
                param=QueryParam(
                    mode=mode,
                    top_k=20,
                    max_token_for_text_unit=4000,
                    max_token_for_global_context=4000,
                    max_token_for_local_context=4000,
                    response_type="Multiple Paragraphs"
                )
            )
            return response
        except Exception as e:
            logger.error(f"Error querying medical knowledge: {e}")
            return f"Erro ao consultar conhecimento médico: {str(e)}"
    
    async def add_custom_medical_content(self, documents: List[str]) -> bool:
        """
        Add custom medical content to the knowledge base.
        
        Args:
            documents: List of medical documents in Portuguese
            
        Returns:
            Success status
        """
        if not self.rag_instance:
            await self.initialize_rag()
        
        try:
            await self.rag_instance.ainsert(documents)
            logger.info(f"Added {len(documents)} custom medical documents")
            return True
        except Exception as e:
            logger.error(f"Error adding custom medical content: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the medical knowledge base."""
        if not self.working_dir.exists():
            return {"status": "not_initialized"}
        
        summary_file = self.working_dir / "population_summary.json"
        if summary_file.exists():
            with open(summary_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        
        return {"status": "no_summary_available"}

# Convenience functions for standalone use
async def initialize_medical_knowledge_pipeline(
    custom_topics: Optional[List[str]] = None,
    articles_per_topic: int = 15
) -> MedicalKnowledgePipeline:
    """
    Initialize and populate medical knowledge pipeline.
    
    Args:
        custom_topics: Custom medical topics (optional)
        articles_per_topic: Number of articles per topic
        
    Returns:
        Initialized and populated pipeline
    """
    pipeline = MedicalKnowledgePipeline()
    await pipeline.populate_with_pubmed_data(custom_topics, articles_per_topic)
    return pipeline

if __name__ == "__main__":
    async def main():
        """Test the medical knowledge pipeline."""
        print("🏥 Inicializando Pipeline de Conhecimento Médico...")
        
        pipeline = MedicalKnowledgePipeline()
        
        # Initialize and populate with a smaller subset for testing
        test_topics = [
            "forensic psychiatry assessment",
            "HCR-20 risk assessment", 
            "avaliação psiquiátrica forense",
            "instrumentos de avaliação psiquiátrica"
        ]
        
        summary = await pipeline.populate_with_pubmed_data(test_topics, articles_per_topic=5)
        print(f"✅ Pipeline populado com {summary['total_documents_inserted']} artigos médicos")
        
        # Test queries in Portuguese
        test_queries = [
            "Quais são os principais instrumentos de avaliação de risco em psiquiatria forense?",
            "Como funciona o HCR-20 na avaliação de risco de violência?",
            "Quais são os critérios para avaliação de imputabilidade penal?"
        ]
        
        for query in test_queries:
            print(f"\n🔍 Consulta: {query}")
            response = await pipeline.query_medical_knowledge(query, mode="hybrid")
            print(f"📄 Resposta: {response[:300]}...")
        
        print("\n🎉 Pipeline de conhecimento médico com integração nativa Ollama está funcionando!")
    
    asyncio.run(main()) 
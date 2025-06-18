import asyncio
import requests
from xml.etree import ElementTree
from custom_medical_rag import CustomMedicalRAG
import logging
from typing import List, Dict, Any
import time

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PubMedToRAG:
    """
    Integrates PubMed data fetching with the custom medical RAG system.
    """
    
    def __init__(self, rag_system: CustomMedicalRAG = None):
        """
        Initialize PubMed to RAG integration.
        
        Args:
            rag_system: CustomMedicalRAG instance (creates new one if None)
        """
        if rag_system is None:
            self.rag = CustomMedicalRAG(
                persist_directory="./pubmed_medical_rag_db",
                collection_name="pubmed_documents"
            )
        else:
            self.rag = rag_system
    
    def fetch_pubmed_abstracts(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        """
        Fetch PubMed abstracts for a given query.
        
        Args:
            query: Search query for PubMed
            max_results: Maximum number of results to fetch
            
        Returns:
            List of dictionaries containing PMID, title, and abstract
        """
        logger.info(f"Fetching PubMed abstracts for query: '{query}' (max: {max_results})")
        
        try:
            # Step 1: Search PubMed for the query
            search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
            search_params = {
                "db": "pubmed",
                "term": query,
                "retmax": max_results,
                "retmode": "json"
            }
            
            search_resp = requests.get(search_url, params=search_params)
            search_resp.raise_for_status()
            
            id_list = search_resp.json()["esearchresult"]["idlist"]
            
            if not id_list:
                logger.warning(f"No results found for query: '{query}'")
                return []
            
            logger.info(f"Found {len(id_list)} PubMed IDs")
            
            # Step 2: Fetch details for each PMID
            fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            fetch_params = {
                "db": "pubmed",
                "id": ",".join(id_list),
                "retmode": "xml"
            }
            
            fetch_resp = requests.get(fetch_url, params=fetch_params)
            fetch_resp.raise_for_status()
            
            root = ElementTree.fromstring(fetch_resp.content)
            
            results = []
            for article in root.findall(".//PubmedArticle"):
                pmid = article.findtext(".//PMID")
                title = article.findtext(".//ArticleTitle")
                abstract = article.findtext(".//Abstract/AbstractText")
                
                # Only include articles with abstracts
                if abstract and title:
                    results.append({
                        "pmid": pmid,
                        "title": title,
                        "abstract": abstract
                    })
            
            logger.info(f"Successfully fetched {len(results)} articles with abstracts")
            return results
            
        except Exception as e:
            logger.error(f"Error fetching PubMed data: {e}")
            return []
    
    def add_pubmed_to_rag(self, query: str, max_results: int = 10) -> Dict[str, Any]:
        """
        Fetch PubMed data and add it to the RAG system.
        
        Args:
            query: Search query for PubMed
            max_results: Maximum number of results to fetch
            
        Returns:
            Dictionary with results summary
        """
        # Fetch PubMed abstracts
        abstracts = self.fetch_pubmed_abstracts(query, max_results)
        
        if not abstracts:
            return {
                "success": False,
                "message": f"No PubMed articles found for query: '{query}'",
                "added_count": 0
            }
        
        # Prepare documents for RAG
        documents = []
        metadata_list = []
        
        for abstract in abstracts:
            # Combine title and abstract for better context
            full_text = f"Title: {abstract['title']}\n\nAbstract: {abstract['abstract']}"
            documents.append(full_text)
            
            metadata_list.append({
                "source": "pubmed",
                "pmid": abstract['pmid'],
                "title": abstract['title'],
                "query": query,
                "type": "research_article"
            })
        
        # Add to RAG system
        self.rag.add_documents(
            documents=documents,
            metadata=metadata_list
        )
        
        return {
            "success": True,
            "message": f"Successfully added {len(abstracts)} PubMed articles to RAG system",
            "added_count": len(abstracts),
            "query": query,
            "articles": abstracts
        }
    
    def batch_add_pubmed_queries(self, queries: List[str], max_results_per_query: int = 5) -> Dict[str, Any]:
        """
        Add multiple PubMed queries to the RAG system.
        
        Args:
            queries: List of search queries
            max_results_per_query: Maximum results per query
            
        Returns:
            Dictionary with batch results summary
        """
        total_added = 0
        results = []
        
        for i, query in enumerate(queries, 1):
            logger.info(f"Processing query {i}/{len(queries)}: '{query}'")
            
            result = self.add_pubmed_to_rag(query, max_results_per_query)
            results.append(result)
            
            if result["success"]:
                total_added += result["added_count"]
            
            # Add delay to be respectful to PubMed API
            if i < len(queries):
                time.sleep(1)
        
        return {
            "total_queries": len(queries),
            "successful_queries": sum(1 for r in results if r["success"]),
            "total_articles_added": total_added,
            "results": results
        }
    
    def query_pubmed_rag(self, query: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Query the RAG system for PubMed-related information.
        
        Args:
            query: Query text
            n_results: Number of results to return
            
        Returns:
            Query results with PubMed metadata
        """
        return self.rag.query(query, n_results=n_results, include_metadata=True)

async def main():
    """
    Example usage of PubMed to RAG integration.
    """
    
    print("🚀 Setting up PubMed to Medical RAG Integration...")
    
    # Initialize PubMed to RAG system
    pubmed_rag = PubMedToRAG()
    
    # Example medical queries for PubMed
    medical_queries = [
        "diabetes type 2 treatment",
        "cardiovascular disease prevention",
        "hypertension management",
        "insulin therapy diabetes",
        "metformin side effects"
    ]
    
    print("📚 Fetching PubMed articles and adding to RAG system...")
    
    # Add PubMed data to RAG system
    batch_result = pubmed_rag.batch_add_pubmed_queries(
        queries=medical_queries,
        max_results_per_query=3  # Be conservative with API calls
    )
    
    print(f"✅ Batch processing complete!")
    print(f"   Total queries: {batch_result['total_queries']}")
    print(f"   Successful queries: {batch_result['successful_queries']}")
    print(f"   Total articles added: {batch_result['total_articles_added']}")
    
    # Get collection info
    info = pubmed_rag.rag.get_collection_info()
    print(f"📊 Collection info: {info}")
    
    # Test queries on the PubMed-enhanced RAG system
    test_queries = [
        "What are the latest treatments for diabetes?",
        "How to prevent heart disease?",
        "What are the side effects of metformin?",
        "Latest research on hypertension",
        "Insulin therapy guidelines"
    ]
    
    print("\n🔍 Testing PubMed-enhanced RAG queries...")
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n--- Query {i}: {query} ---")
        
        try:
            # Perform the query
            results = pubmed_rag.query_pubmed_rag(query, n_results=3)
            
            print(f"Found {len(results['results'])} relevant documents:")
            for j, result in enumerate(results['results'], 1):
                print(f"\n  Document {j}:")
                print(f"    Distance: {result['distance']:.4f}")
                
                # Show metadata if available
                if 'metadata' in result and result['metadata']:
                    metadata = result['metadata']
                    print(f"    PMID: {metadata.get('pmid', 'N/A')}")
                    print(f"    Source: {metadata.get('source', 'N/A')}")
                
                # Show title if available in metadata
                if 'metadata' in result and result['metadata'] and 'title' in result['metadata']:
                    print(f"    Title: {result['metadata']['title'][:100]}...")
                
                print(f"    Text: {result['document'][:200]}...")
                
        except Exception as e:
            print(f"Error processing query: {e}")
    
    print("\n🎉 PubMed-enhanced Medical RAG system is ready!")
    
    # Example of how to add more PubMed data later
    print("\n📝 To add more PubMed data later:")
    print("""
    pubmed_rag = PubMedToRAG()
    result = pubmed_rag.add_pubmed_to_rag('your medical query here', max_results=10)
    print(result)
    """)
    
    # Example of how to query the enhanced system
    print("\n🔧 To query the PubMed-enhanced system:")
    print("""
    results = pubmed_rag.query_pubmed_rag('Your medical question here', n_results=5)
    for result in results['results']:
        print(f"PMID: {result['metadata']['pmid']}")
        print(f"Title: {result['metadata']['title']}")
        print(f"Abstract: {result['document'][:200]}...")
    """)

if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main()) 
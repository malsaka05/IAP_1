import asyncio
import chromadb
from chromadb.config import Settings
from biobert_embedding import biobert_embedding_function
import logging
from typing import List, Dict, Any, Optional
import json
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CustomMedicalRAG:
    """
    Custom Medical RAG system using ChromaDB and BioBERT embeddings.
    """
    
    def __init__(self, 
                 persist_directory: str = "./medical_rag_db",
                 collection_name: str = "medical_documents",
                 embedding_function=None):
        """
        Initialize the custom medical RAG system.
        
        Args:
            persist_directory: Directory to persist ChromaDB data
            collection_name: Name of the ChromaDB collection
            embedding_function: Function to generate embeddings (defaults to BioBERT)
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # Use BioBERT by default if no embedding function provided
        if embedding_function is None:
            self.embedding_function = biobert_embedding_function
        else:
            self.embedding_function = embedding_function
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=collection_name)
            logger.info(f"Loaded existing collection: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "Medical documents with BioBERT embeddings"}
            )
            logger.info(f"Created new collection: {collection_name}")
    
    def add_documents(self, documents: List[str], 
                     ids: Optional[List[str]] = None,
                     metadata: Optional[List[Dict[str, Any]]] = None) -> None:
        """
        Add documents to the RAG system.
        
        Args:
            documents: List of document texts
            ids: Optional list of document IDs
            metadata: Optional list of metadata dictionaries
        """
        if not documents:
            return
        
        # Generate IDs if not provided
        if ids is None:
            import hashlib
            ids = [hashlib.md5(doc.encode()).hexdigest() for doc in documents]
        
        # Generate metadata if not provided
        if metadata is None:
            metadata = [{"source": "medical_document", "type": "text"} for _ in documents]
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(documents)} documents...")
        embeddings = self.embedding_function(documents)
        
        # Add to ChromaDB
        self.collection.add(
            documents=documents,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadata
        )
        
        logger.info(f"Successfully added {len(documents)} documents to RAG system")
    
    def query(self, 
              query: str, 
              n_results: int = 5,
              include_metadata: bool = True) -> Dict[str, Any]:
        """
        Query the RAG system.
        
        Args:
            query: Query text
            n_results: Number of results to return
            include_metadata: Whether to include metadata in results
            
        Returns:
            Dictionary containing query results
        """
        # Generate query embedding
        query_embedding = self.embedding_function([query])[0]
        
        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted_results = {
            "query": query,
            "results": []
        }
        
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                result = {
                    "document": doc,
                    "distance": results['distances'][0][i] if results['distances'] else None,
                    "id": results['ids'][0][i] if results['ids'] else None
                }
                
                if include_metadata and results['metadatas'] and results['metadatas'][0]:
                    result["metadata"] = results['metadatas'][0][i]
                
                formatted_results["results"].append(result)
        
        return formatted_results
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the collection.
        
        Returns:
            Dictionary with collection information
        """
        count = self.collection.count()
        return {
            "collection_name": self.collection_name,
            "document_count": count,
            "persist_directory": self.persist_directory
        }
    
    def delete_documents(self, ids: List[str]) -> None:
        """
        Delete documents by IDs.
        
        Args:
            ids: List of document IDs to delete
        """
        self.collection.delete(ids=ids)
        logger.info(f"Deleted {len(ids)} documents")
    
    def update_document(self, 
                       doc_id: str, 
                       new_document: str,
                       new_metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Update a document.
        
        Args:
            doc_id: Document ID to update
            new_document: New document text
            new_metadata: New metadata
        """
        # Generate new embedding
        new_embedding = self.embedding_function([new_document])[0]
        
        # Update in ChromaDB
        self.collection.update(
            ids=[doc_id],
            documents=[new_document],
            embeddings=[new_embedding],
            metadatas=[new_metadata] if new_metadata else None
        )
        
        logger.info(f"Updated document: {doc_id}")

async def main():
    """
    Example usage of the custom medical RAG system.
    """
    
    print("🚀 Setting up Custom Medical RAG with BioBERT...")
    
    # Initialize RAG system
    rag = CustomMedicalRAG(
        persist_directory="./custom_medical_rag_db",
        collection_name="medical_documents"
    )
    
    # Sample medical documents
    medical_documents = [
        """
        Diabetes mellitus type 2 is a chronic metabolic disorder characterized by high blood sugar, 
        insulin resistance, and relative lack of insulin. Common symptoms include increased thirst, 
        frequent urination, and unexplained weight loss. Treatment typically involves lifestyle changes, 
        oral medications like metformin, and sometimes insulin therapy.
        """,
        
        """
        Metformin is the first-line medication for the treatment of type 2 diabetes. It works by 
        decreasing glucose production in the liver and increasing insulin sensitivity in muscle cells. 
        Common side effects include gastrointestinal upset, but it is generally well-tolerated and 
        has been shown to reduce cardiovascular complications.
        """,
        
        """
        Cardiovascular disease (CVD) is a class of diseases that involve the heart or blood vessels. 
        It includes coronary artery disease, heart failure, and stroke. Risk factors include diabetes, 
        hypertension, smoking, and high cholesterol. Prevention strategies include regular exercise, 
        healthy diet, and medication when necessary.
        """,
        
        """
        Hypertension, or high blood pressure, is a condition where the force of blood against artery 
        walls is too high. It's often called the 'silent killer' because it typically has no symptoms 
        but can lead to serious health problems including heart attack, stroke, and kidney disease. 
        Treatment includes lifestyle modifications and antihypertensive medications.
        """,
        
        """
        Insulin is a hormone produced by the pancreas that regulates blood glucose levels. In type 1 
        diabetes, the body doesn't produce insulin. In type 2 diabetes, the body becomes resistant to 
        insulin or doesn't produce enough. Insulin therapy is essential for type 1 diabetes and may 
        be needed for type 2 diabetes when other treatments fail.
        """
    ]
    
    print("📚 Adding medical documents...")
    
    # Add documents to the RAG system
    rag.add_documents(medical_documents)
    
    print("✅ Documents added successfully!")
    
    # Get collection info
    info = rag.get_collection_info()
    print(f"📊 Collection info: {info}")
    
    # Test queries
    test_queries = [
        "What are the symptoms of diabetes type 2?",
        "How does metformin work to treat diabetes?",
        "What are the risk factors for cardiovascular disease?",
        "What is the relationship between diabetes and heart disease?",
        "How is insulin used in diabetes treatment?"
    ]
    
    print("\n🔍 Testing medical queries...")
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n--- Query {i}: {query} ---")
        
        try:
            # Perform the query
            results = rag.query(query, n_results=3)
            
            print(f"Found {len(results['results'])} relevant documents:")
            for j, result in enumerate(results['results'], 1):
                print(f"\n  Document {j}:")
                print(f"    Distance: {result['distance']:.4f}")
                print(f"    Text: {result['document'][:200]}...")
                
        except Exception as e:
            print(f"Error processing query: {e}")
    
    print("\n🎉 Custom Medical RAG system is ready!")
    
    # Example of how to add more documents later
    print("\n📝 To add more documents later:")
    print("rag.add_documents(['New medical document text here'])")
    
    # Example of how to query with different parameters
    print("\n🔧 To query with custom parameters:")
    print("results = rag.query('Your medical question here', n_results=10)")

if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main()) 
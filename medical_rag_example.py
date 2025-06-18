import asyncio
from lightrag.lightrag import LightRAG
from biobert_embedding import biobert_embedding_function, create_biobert_embedding_function
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def main():
    """
    Complete example of using BioBERT with LightRAG for medical information retrieval.
    """
    
    print("🚀 Setting up Medical RAG with BioBERT...")
    
    # Option 1: Use the default BioBERT embedding function
    rag = LightRAG(
        working_dir="./medical_rag_cache",
        embedding_func=biobert_embedding_function,
        chunk_token_size=512,  # Smaller chunks for medical text
        chunk_overlap_token_size=50,
        top_k=10,  # Retrieve top 10 most relevant chunks
        enable_llm_cache=True
    )
    
    # Option 2: Use a custom BioBERT function with specific parameters
    # custom_embedding_func = create_biobert_embedding_function(
    #     model_name="dmis-lab/biobert-large-cased-v1.1",  # Use large model for better performance
    #     max_length=512
    # )
    # rag = LightRAG(
    #     working_dir="./medical_rag_cache_large",
    #     embedding_func=custom_embedding_func,
    #     chunk_token_size=512,
    #     chunk_overlap_token_size=50
    # )
    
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
    
    print("📚 Inserting medical documents...")
    
    # Insert documents into the RAG system
    await rag.insert(medical_documents)
    
    print("✅ Documents inserted successfully!")
    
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
            response = await rag.query(query)
            print(f"Response: {response}")
            
        except Exception as e:
            print(f"Error processing query: {e}")
    
    print("\n🎉 Medical RAG system is ready!")
    
    # Example of how to add more documents later
    print("\n📝 To add more documents later:")
    print("await rag.insert(['New medical document text here'])")
    
    # Example of how to query with specific parameters
    print("\n🔧 To query with custom parameters:")
    print("""
    from lightrag.lightrag import QueryParam
    
    custom_param = QueryParam(
        mode='global',
        top_k=5,
        max_token_for_text_unit=2000
    )
    
    response = await rag.query('Your medical question here', param=custom_param)
    """)

if __name__ == "__main__":
    # Run the async main function
    asyncio.run(main()) 
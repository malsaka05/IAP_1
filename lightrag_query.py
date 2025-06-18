import chromadb
from transformers import AutoTokenizer, AutoModel
import torch
from lightrag import LightRAG

# Load BioBERT model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
model = AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.1")

def embed_text(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    return embedding

# Connect to ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection("pubmed")

# Set up LightRAG
rag = LightRAG(
    collection=collection,
    embedding_function=embed_text
)

if __name__ == "__main__":
    user_query = "What are the main complications of diabetes?"
    top_k = 5
    print(f"Retrieving top {top_k} results for: {user_query}")
    results = rag.retrieve(user_query, k=top_k)
    for i, doc in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(f"PMID: {doc['metadata']['pmid']}")
        print(f"Title: {doc['metadata']['title']}")
        print(f"Abstract: {doc['document']}")
import chromadb
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
import os

# Load BioBERT model and tokenizer (same as before)
tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
model = AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.1")

def embed_text(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    return embedding

# Connect to ChromaDB
print("ChromaDB will persist to:", os.path.abspath("./chroma_db"))
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection("pubmed")

def query_chromadb(query, top_k=3):
    query_emb = embed_text(query)
    # ChromaDB expects a list of queries
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    return results

if __name__ == "__main__":
    user_query = "What are the main complications of diabetes?"
    top_k = 19  # Retrieve all documents in the collection
    print(f"Number of documents in collection: {collection.count()}")
    print(f"Querying ChromaDB for: {user_query}")
    results = query_chromadb(user_query, top_k=top_k)
    num_results = len(results['documents'][0])
    if num_results == 0:
        print("No results found. Raw results:")
        print(results)
    else:
        for i in range(num_results):
            print(f"\nResult {i+1}:")
            print(f"Distance: {results['distances'][0][i]:.4f}")
            print(f"PMID: {results['metadatas'][0][i]['pmid']}")
            print(f"Title: {results['metadatas'][0][i]['title']}")
            print(f"Abstract: {results['documents'][0][i]}")
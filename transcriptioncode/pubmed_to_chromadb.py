import requests
from xml.etree import ElementTree
from transformers import AutoTokenizer, AutoModel
import torch
import numpy as np
import chromadb
import os

print("ChromaDB will persist to:", os.path.abspath("./chroma_db"))

# 1. Fetch PubMed abstracts
def fetch_pubmed_abstracts(query, max_results=10):
    search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    search_params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json"
    }
    search_resp = requests.get(search_url, params=search_params)
    id_list = search_resp.json()["esearchresult"]["idlist"]

    fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    fetch_params = {
        "db": "pubmed",
        "id": ",".join(id_list),
        "retmode": "xml"
    }
    fetch_resp = requests.get(fetch_url, params=fetch_params)
    root = ElementTree.fromstring(fetch_resp.content)

    results = []
    for article in root.findall(".//PubmedArticle"):
        pmid = article.findtext(".//PMID")
        title = article.findtext(".//ArticleTitle")
        abstract = article.findtext(".//Abstract/AbstractText")
        if abstract:  # Only include if abstract exists
            results.append({
                "pmid": pmid,
                "title": title,
                "abstract": abstract
            })
    return results

# 2. Embed abstracts with BioBERT
tokenizer = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
model = AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.1")

def embed_text(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    return embedding

# 3. Store in ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection("pubmed")

def store_in_chromadb(docs):
    for doc in docs:
        emb = embed_text(doc["abstract"])
        # ChromaDB expects lists for batch add, so wrap in []
        collection.add(
            embeddings=[emb],
            documents=[doc["abstract"]],
            metadatas=[{"pmid": doc["pmid"], "title": doc["title"]}],
            ids=[doc["pmid"]]
        )

if __name__ == "__main__":
    query = "diabetes"
    max_results = 20
    print(f"Fetching PubMed abstracts for query: {query}")
    abstracts = fetch_pubmed_abstracts(query, max_results)
    print(f"Fetched {len(abstracts)} abstracts. Embedding and storing in ChromaDB...")
    store_in_chromadb(abstracts)
    print("Done! All abstracts embedded and stored in ChromaDB.")
    print("Number of documents in collection after ingestion:", collection.count())
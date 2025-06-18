import requests
from xml.etree import ElementTree

def fetch_pubmed_abstracts(query, max_results=10):
    # Step 1: Search PubMed for the query
    search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    search_params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json"
    }
    search_resp = requests.get(search_url, params=search_params)
    id_list = search_resp.json()["esearchresult"]["idlist"]

    # Step 2: Fetch details for each PMID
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
        results.append({
            "pmid": pmid,
            "title": title,
            "abstract": abstract
        })

    return results

# Example usage:
if __name__ == "__main__":
    query = "diabetes"
    abstracts = fetch_pubmed_abstracts(query, max_results=5)
    for i, a in enumerate(abstracts, 1):
        print(f"\nResult {i}:")
        print(f"PMID: {a['pmid']}")
        print(f"Title: {a['title']}")
        print(f"Abstract: {a['abstract']}\n")
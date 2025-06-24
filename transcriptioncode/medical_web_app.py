from flask import Flask, render_template, request, jsonify, session
from transcriptioncode.pubmed_to_rag import PubMedToRAG
from custom_medical_rag import CustomMedicalRAG
import logging
import json
from datetime import datetime
import os
import requests

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'medical_rag_secret_key_2024'

# Initialize the PubMed RAG system
pubmed_rag = PubMedToRAG()

OLLAMA_MODEL = "gemma3:4b"  # Change to your preferred model/tag
OLLAMA_ENDPOINT = "http://localhost:11434/api/generate"

@app.route('/')
def index():
    """Main page with all features."""
    # Get collection info
    try:
        info = pubmed_rag.rag.get_collection_info()
        document_count = info.get('document_count', 0)
    except:
        document_count = 0
    
    return render_template('index.html', document_count=document_count)

@app.route('/add_pubmed', methods=['POST'])
def add_pubmed():
    """Add PubMed articles for a medical topic."""
    try:
        data = request.get_json()
        query = data.get('query', '').strip()
        max_results = int(data.get('max_results', 5))
        
        if not query:
            return jsonify({'success': False, 'message': 'Query is required'})
        
        # Add PubMed articles to RAG system
        result = pubmed_rag.add_pubmed_to_rag(query, max_results)
        
        if result['success']:
            # Get updated collection info
            info = pubmed_rag.rag.get_collection_info()
            
            return jsonify({
                'success': True,
                'message': result['message'],
                'articles_added': result['added_count'],
                'total_documents': info.get('document_count', 0),
                'articles': result.get('articles', [])
            })
        else:
            return jsonify({'success': False, 'message': result['message']})
            
    except Exception as e:
        logger.error(f"Error adding PubMed articles: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/query', methods=['POST'])
def query_rag():
    """Query the medical RAG system."""
    try:
        data = request.get_json()
        query = data.get('query', '').strip()
        n_results = int(data.get('n_results', 5))
        language = data.get('language', 'english')
        
        if not query:
            return jsonify({'success': False, 'message': 'Query is required'})
        
        # Query the RAG system
        results = pubmed_rag.query_pubmed_rag(query, n_results)
        
        # Format results with citations
        formatted_results = []
        for result in results['results']:
            formatted_result = {
                'document': result['document'],
                'distance': result['distance'],
                'metadata': result.get('metadata', {}),
                'citation': format_citation(result.get('metadata', {}))
            }
            formatted_results.append(formatted_result)
        
        return jsonify({
            'success': True,
            'query': query,
            'language': language,
            'results': formatted_results,
            'total_found': len(formatted_results)
        })
        
    except Exception as e:
        logger.error(f"Error querying RAG system: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/chatbot', methods=['POST'])
def chatbot():
    """Medical chatbot using RAG system and Ollama LLM."""
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        language = data.get('language', 'english')
        
        if not user_message:
            return jsonify({'success': False, 'message': 'Message is required'})
        
        # Query RAG system for relevant medical information
        results = pubmed_rag.query_pubmed_rag(user_message, n_results=3)
        
        if results['results']:
            # Compose context from RAG
            context = "\n\n".join([r['document'] for r in results['results']])
            # Compose system prompt
            system_prompt = (
                "You are a medical assistant. Use ONLY the provided context from medical literature to answer the user's question. "
                "If the answer is not in the context, say 'I don't know.'\n\n"
                "Context:\n{context}\n\n"
                "Question: {question}\n"
                "Answer:"
            )
            prompt = system_prompt.format(context=context, question=user_message)
            payload = {
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            }
            try:
                ollama_resp = requests.post(OLLAMA_ENDPOINT, json=payload, timeout=120)
                ollama_resp.raise_for_status()
                llm_answer = ollama_resp.json().get("response", "[No answer from LLM]")
            except Exception as e:
                logger.error(f"Ollama LLM error: {e}")
                llm_answer = generate_chatbot_response(user_message, results['results'][0], language)
            metadata = results['results'][0].get('metadata', {})
            return jsonify({
                'success': True,
                'response': llm_answer,
                'sources': [format_citation(metadata)],
                'confidence': 1.0 - (results['results'][0]['distance'] / 100)
            })
        else:
            return jsonify({
                'success': False,
                'message': 'No relevant medical information found. Please try a different query.'
            })
            
    except Exception as e:
        logger.error(f"Error in chatbot: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/collection_info')
def collection_info():
    """Get information about the medical knowledge base."""
    try:
        info = pubmed_rag.rag.get_collection_info()
        return jsonify({
            'success': True,
            'info': info
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

def format_citation(metadata):
    """Format citation for PubMed articles."""
    if not metadata or metadata.get('source') != 'pubmed':
        return "Source: Medical Knowledge Base"
    
    pmid = metadata.get('pmid', 'N/A')
    title = metadata.get('title', 'Unknown Title')
    
    citation = {
        'pmid': pmid,
        'title': title,
        'pubmed_url': f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        'citation_text': f"{title}. PMID: {pmid}"
    }
    
    return citation

def generate_chatbot_response(user_message, result, language):
    """Generate a chatbot response based on RAG results."""
    metadata = result.get('metadata', {})
    document = result['document']
    
    if language.lower() == 'portuguese':
        # Portuguese response
        response = f"""Com base na pesquisa médica mais recente:

{extract_key_info(document)}

**Fonte:** {metadata.get('title', 'Artigo médico')}
**PMID:** {metadata.get('pmid', 'N/A')}

Para mais detalhes, consulte o artigo original no PubMed."""
    else:
        # English response
        response = f"""Based on the latest medical research:

{extract_key_info(document)}

**Source:** {metadata.get('title', 'Medical article')}
**PMID:** {metadata.get('pmid', 'N/A')}

For more details, please refer to the original article on PubMed."""
    
    return response

def extract_key_info(document):
    """Extract key information from the document."""
    # Simple extraction - in a real system, you might use more sophisticated NLP
    lines = document.split('\n')
    key_info = []
    
    for line in lines:
        if line.strip() and ('Abstract:' in line or 'Title:' in line):
            key_info.append(line.strip())
    
    return '\n'.join(key_info[:3])  # Return first 3 relevant lines

# Create templates directory and HTML files
def create_templates():
    """Create the templates directory and HTML files."""
    templates_dir = 'templates'
    if not os.path.exists(templates_dir):
        os.makedirs(templates_dir)
    
    # Create base template
    base_html = '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{% block title %}Medical RAG System{% endblock %}</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        .feature-card { transition: transform 0.2s; }
        .feature-card:hover { transform: translateY(-5px); }
        .chat-container { height: 400px; overflow-y: auto; }
        .result-card { border-left: 4px solid #007bff; }
        .citation { background-color: #f8f9fa; padding: 10px; border-radius: 5px; }
        .loading { display: none; }
    </style>
</head>
<body>
    <nav class="navbar navbar-expand-lg navbar-dark bg-primary">
        <div class="container">
            <a class="navbar-brand" href="#">
                <i class="fas fa-heartbeat me-2"></i>Medical RAG System
            </a>
        </div>
    </nav>

    <div class="container mt-4">
        {% block content %}{% endblock %}
    </div>

    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/js/bootstrap.bundle.min.js"></script>
    {% block scripts %}{% endblock %}
</body>
</html>'''
    
    # Create index template
    index_html = '''{% extends "base.html" %}

{% block content %}
<div class="row">
    <div class="col-md-12 mb-4">
        <div class="card">
            <div class="card-body text-center">
                <h1 class="card-title">
                    <i class="fas fa-brain text-primary me-2"></i>
                    Medical Research Assistant
                </h1>
                <p class="card-text">Powered by BioBERT embeddings and PubMed research</p>
                <div class="badge bg-success fs-6">
                    <i class="fas fa-database me-1"></i>
                    {{ document_count }} medical documents indexed
                </div>
            </div>
        </div>
    </div>
</div>

<div class="row">
    <!-- Add PubMed Articles -->
    <div class="col-md-6 mb-4">
        <div class="card feature-card h-100">
            <div class="card-header bg-primary text-white">
                <h5><i class="fas fa-plus-circle me-2"></i>Add Medical Topics</h5>
            </div>
            <div class="card-body">
                <form id="addPubmedForm">
                    <div class="mb-3">
                        <label for="pubmedQuery" class="form-label">Medical Topic</label>
                        <input type="text" class="form-control" id="pubmedQuery" 
                               placeholder="e.g., diabetes treatment, cancer immunotherapy">
                    </div>
                    <div class="mb-3">
                        <label for="maxResults" class="form-label">Number of Articles</label>
                        <select class="form-select" id="maxResults">
                            <option value="3">3 articles</option>
                            <option value="5" selected>5 articles</option>
                            <option value="10">10 articles</option>
                        </select>
                    </div>
                    <button type="submit" class="btn btn-primary">
                        <i class="fas fa-search me-1"></i>Fetch from PubMed
                    </button>
                </form>
                <div id="addPubmedResult" class="mt-3"></div>
            </div>
        </div>
    </div>

    <!-- Medical Chatbot -->
    <div class="col-md-6 mb-4">
        <div class="card feature-card h-100">
            <div class="card-header bg-success text-white">
                <h5><i class="fas fa-robot me-2"></i>Medical Chatbot</h5>
            </div>
            <div class="card-body">
                <div class="mb-3">
                    <label for="chatLanguage" class="form-label">Language</label>
                    <select class="form-select" id="chatLanguage">
                        <option value="english">English</option>
                        <option value="portuguese">Portuguese</option>
                    </select>
                </div>
                <div class="chat-container border rounded p-3 mb-3" id="chatContainer">
                    <div class="text-muted text-center">Start a conversation about medical topics...</div>
                </div>
                <form id="chatForm">
                    <div class="input-group">
                        <input type="text" class="form-control" id="chatMessage" 
                               placeholder="Ask about medical conditions, treatments...">
                        <button type="submit" class="btn btn-success">
                            <i class="fas fa-paper-plane"></i>
                        </button>
                    </div>
                </form>
            </div>
        </div>
    </div>
</div>

<div class="row">
    <!-- Search Medical Knowledge -->
    <div class="col-md-12 mb-4">
        <div class="card feature-card">
            <div class="card-header bg-info text-white">
                <h5><i class="fas fa-search me-2"></i>Search Medical Knowledge</h5>
            </div>
            <div class="card-body">
                <form id="searchForm">
                    <div class="row">
                        <div class="col-md-8">
                            <input type="text" class="form-control" id="searchQuery" 
                                   placeholder="Search for medical information...">
                        </div>
                        <div class="col-md-2">
                            <select class="form-select" id="searchLanguage">
                                <option value="english">English</option>
                                <option value="portuguese">Portuguese</option>
                            </select>
                        </div>
                        <div class="col-md-2">
                            <button type="submit" class="btn btn-info w-100">
                                <i class="fas fa-search me-1"></i>Search
                            </button>
                        </div>
                    </div>
                </form>
                <div id="searchResults" class="mt-4"></div>
            </div>
        </div>
    </div>
</div>
{% endblock %}

{% block scripts %}
<script>
// Add PubMed Articles
document.getElementById('addPubmedForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const query = document.getElementById('pubmedQuery').value;
    const maxResults = document.getElementById('maxResults').value;
    const resultDiv = document.getElementById('addPubmedResult');
    
    resultDiv.innerHTML = '<div class="alert alert-info">Fetching articles from PubMed...</div>';
    
    try {
        const response = await fetch('/add_pubmed', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({query, max_results: parseInt(maxResults)})
        });
        
        const data = await response.json();
        
        if (data.success) {
            resultDiv.innerHTML = `
                <div class="alert alert-success">
                    <i class="fas fa-check-circle me-2"></i>
                    ${data.message}<br>
                    <strong>Articles added:</strong> ${data.articles_added}<br>
                    <strong>Total documents:</strong> ${data.total_documents}
                </div>
            `;
            document.getElementById('pubmedQuery').value = '';
        } else {
            resultDiv.innerHTML = `<div class="alert alert-danger">${data.message}</div>`;
        }
    } catch (error) {
        resultDiv.innerHTML = `<div class="alert alert-danger">Error: ${error.message}</div>`;
    }
});

// Medical Chatbot
document.getElementById('chatForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const message = document.getElementById('chatMessage').value;
    const language = document.getElementById('chatLanguage').value;
    const container = document.getElementById('chatContainer');
    
    if (!message.trim()) return;
    
    // Add user message
    container.innerHTML += `
        <div class="d-flex justify-content-end mb-2">
            <div class="bg-primary text-white p-2 rounded" style="max-width: 70%;">
                ${message}
            </div>
        </div>
    `;
    
    document.getElementById('chatMessage').value = '';
    
    // Add loading indicator
    container.innerHTML += `
        <div class="d-flex justify-content-start mb-2">
            <div class="bg-light p-2 rounded" style="max-width: 70%;">
                <i class="fas fa-spinner fa-spin me-2"></i>Thinking...
            </div>
        </div>
    `;
    
    container.scrollTop = container.scrollHeight;
    
    try {
        const response = await fetch('/chatbot', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({message, language})
        });
        
        const data = await response.json();
        
        // Remove loading indicator
        container.removeChild(container.lastChild);
        
        if (data.success) {
            container.innerHTML += `
                <div class="d-flex justify-content-start mb-2">
                    <div class="bg-light p-2 rounded" style="max-width: 70%;">
                        ${data.response.replace(/\\n/g, '<br>')}
                        <hr class="my-2">
                        <small class="text-muted">
                            <i class="fas fa-link me-1"></i>
                            <a href="${data.sources[0].pubmed_url}" target="_blank">
                                View on PubMed (PMID: ${data.sources[0].pmid})
                            </a>
                        </small>
                    </div>
                </div>
            `;
        } else {
            container.innerHTML += `
                <div class="d-flex justify-content-start mb-2">
                    <div class="bg-warning p-2 rounded" style="max-width: 70%;">
                        ${data.message}
                    </div>
                </div>
            `;
        }
    } catch (error) {
        container.removeChild(container.lastChild);
        container.innerHTML += `
            <div class="d-flex justify-content-start mb-2">
                <div class="bg-danger text-white p-2 rounded" style="max-width: 70%;">
                    Error: ${error.message}
                </div>
            </div>
        `;
    }
    
    container.scrollTop = container.scrollHeight;
});

// Search Medical Knowledge
document.getElementById('searchForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    const query = document.getElementById('searchQuery').value;
    const language = document.getElementById('searchLanguage').value;
    const resultsDiv = document.getElementById('searchResults');
    
    if (!query.trim()) return;
    
    resultsDiv.innerHTML = '<div class="text-center"><i class="fas fa-spinner fa-spin fa-2x"></i></div>';
    
    try {
        const response = await fetch('/query', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({query, language, n_results: 5})
        });
        
        const data = await response.json();
        
        if (data.success) {
            let html = `<h5>Found ${data.total_found} relevant documents:</h5>`;
            
            data.results.forEach((result, index) => {
                html += `
                    <div class="card result-card mb-3">
                        <div class="card-body">
                            <h6 class="card-title">Result ${index + 1}</h6>
                            <p class="card-text">${result.document.substring(0, 300)}...</p>
                            <div class="citation">
                                <strong>Citation:</strong> ${result.citation.citation_text}<br>
                                <a href="${result.citation.pubmed_url}" target="_blank" class="btn btn-sm btn-outline-primary">
                                    <i class="fas fa-external-link-alt me-1"></i>View on PubMed
                                </a>
                            </div>
                            <small class="text-muted">Relevance score: ${(1 - result.distance/100).toFixed(2)}</small>
                        </div>
                    </div>
                `;
            });
            
            resultsDiv.innerHTML = html;
        } else {
            resultsDiv.innerHTML = `<div class="alert alert-warning">${data.message}</div>`;
        }
    } catch (error) {
        resultsDiv.innerHTML = `<div class="alert alert-danger">Error: ${error.message}</div>`;
    }
});
</script>
{% endblock %}'''
    
    # Write files
    with open(os.path.join(templates_dir, 'base.html'), 'w', encoding='utf-8') as f:
        f.write(base_html)
    
    with open(os.path.join(templates_dir, 'index.html'), 'w', encoding='utf-8') as f:
        f.write(index_html)

if __name__ == '__main__':
    # Create templates
    create_templates()
    
    print("🚀 Starting Medical RAG Web Application...")
    print("📱 Open your browser and go to: http://localhost:5000")
    print("🔧 Features available:")
    print("   - Add PubMed articles to knowledge base")
    print("   - Search medical information in English/Portuguese")
    print("   - Medical chatbot with citations")
    print("   - Direct links to PubMed articles")
    
    app.run(debug=True, host='0.0.0.0', port=5000) 
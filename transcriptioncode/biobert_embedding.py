import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from typing import List, Union
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BioBERTEmbedder:
    """
    BioBERT embedding class for medical text embedding.
    Uses dmis-lab/biobert-base-cased-v1.1 model.
    """
    
    def __init__(self, model_name: str = "dmis-lab/biobert-base-cased-v1.1", 
                 device: str = None, max_length: int = 512):
        """
        Initialize BioBERT embedder.
        
        Args:
            model_name: HuggingFace model name
            device: Device to use ('cuda', 'cpu', or None for auto-detection)
            max_length: Maximum sequence length for tokenization
        """
        self.model_name = model_name
        self.max_length = max_length
        
        # Auto-detect device if not specified
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
            
        logger.info(f"Loading BioBERT model: {model_name}")
        logger.info(f"Using device: {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        # Set padding token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        logger.info("BioBERT model loaded successfully!")
    
    def embed_texts(self, texts: List[str], batch_size: int = 8) -> List[List[float]]:
        """
        Embed a list of texts using BioBERT.
        
        Args:
            texts: List of text strings to embed
            batch_size: Batch size for processing
            
        Returns:
            List of embedding vectors (each vector is a list of floats)
        """
        if not texts:
            return []
        
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            
            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use [CLS] token embedding (first token) as sentence representation
                embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            
            # Convert to list of lists
            batch_embeddings = embeddings.tolist()
            all_embeddings.extend(batch_embeddings)
        
        return all_embeddings
    
    def embed_single_text(self, text: str) -> List[float]:
        """
        Embed a single text.
        
        Args:
            text: Text string to embed
            
        Returns:
            Embedding vector as a list of floats
        """
        embeddings = self.embed_texts([text])
        return embeddings[0] if embeddings else []

# Global embedder instance
_embedder = None

def get_biobert_embedder(model_name: str = "dmis-lab/biobert-base-cased-v1.1", 
                        device: str = None, max_length: int = 512) -> BioBERTEmbedder:
    """
    Get or create a global BioBERT embedder instance.
    
    Args:
        model_name: HuggingFace model name
        device: Device to use
        max_length: Maximum sequence length
        
    Returns:
        BioBERTEmbedder instance
    """
    global _embedder
    if _embedder is None:
        _embedder = BioBERTEmbedder(model_name, device, max_length)
    return _embedder

def biobert_embedding_function(texts: List[str]) -> List[List[float]]:
    """
    LightRAG-compatible embedding function using BioBERT.
    
    Args:
        texts: List of text strings to embed
        
    Returns:
        List of embedding vectors (each vector is a list of floats)
    """
    embedder = get_biobert_embedder()
    return embedder.embed_texts(texts)

# Add embedding dimension attribute for LightRAG compatibility
biobert_embedding_function.embedding_dim = 768  # BioBERT base model has 768 dimensions

# Alternative models you can use:
BIOBERT_MODELS = {
    "dmis-lab/biobert-base-cased-v1.1": "Base BioBERT model (recommended)",
    "dmis-lab/biobert-base-cased-v1.2": "Updated BioBERT base model",
    "dmis-lab/biobert-large-cased-v1.1": "Large BioBERT model (better performance, slower)",
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract": "PubMedBERT (alternative)",
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext": "PubMedBERT with full text"
}

def create_biobert_embedding_function(model_name: str = "dmis-lab/biobert-base-cased-v1.1",
                                    device: str = None, 
                                    max_length: int = 512):
    """
    Create a custom BioBERT embedding function with specific parameters.
    
    Args:
        model_name: HuggingFace model name
        device: Device to use
        max_length: Maximum sequence length
        
    Returns:
        Embedding function compatible with LightRAG
    """
    embedder = BioBERTEmbedder(model_name, device, max_length)
    
    def embedding_function(texts: List[str]) -> List[List[float]]:
        return embedder.embed_texts(texts)
    
    # Add embedding dimension attribute for LightRAG compatibility
    embedding_function.embedding_dim = 768  # BioBERT models have 768 dimensions
    
    return embedding_function

# Example usage and testing
if __name__ == "__main__":
    # Test the embedding function
    test_texts = [
        "The patient was diagnosed with diabetes mellitus type 2.",
        "Treatment with metformin showed significant improvement in blood glucose levels.",
        "Cardiovascular disease is a major complication of diabetes."
    ]
    
    print("Testing BioBERT embedding function...")
    embeddings = biobert_embedding_function(test_texts)
    
    print(f"Generated {len(embeddings)} embeddings")
    print(f"Each embedding has {len(embeddings[0])} dimensions")
    print(f"First embedding (first 10 values): {embeddings[0][:10]}")
    
    # Test with LightRAG
    print("\nTo use with LightRAG:")
    print("from lightrag.lightrag import LightRAG")
    print("from biobert_embedding import biobert_embedding_function")
    print("")
    print("rag = LightRAG(")
    print("    working_dir='./medical_rag_cache',")
    print("    embedding_func=biobert_embedding_function")
    print(")") 
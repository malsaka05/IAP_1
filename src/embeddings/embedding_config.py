"""
Embedding configuration and model management
Handles loading and configuring embedding models for Portuguese text
"""

from typing import Dict, Any, Optional, List
from pathlib import Path
from loguru import logger

from ..utils.config import get_embedding_config, get_performance_config


class EmbeddingConfig:
    """Configuration manager for embedding models"""
    
    def __init__(self):
        self.embedding_config = get_embedding_config()
        self.performance_config = get_performance_config()
        
        # Model configurations
        self.biobert_config = self.embedding_config.get('biobert', {})
        self.sentence_transformer_config = self.embedding_config.get('sentence_transformer', {})
        
        # Performance settings
        self.batch_size = self.performance_config.get('batch_size', 32)
        self.max_workers = self.performance_config.get('max_workers', 4)
        
        # Model paths and settings
        self.biobert_model = self.biobert_config.get('model_name', 'neuralmind/bert-base-portuguese-cased')
        self.sentence_transformer_model = self.sentence_transformer_config.get('model_name', 'distiluse-base-multilingual-cased')
        
        # Model parameters
        self.max_length = self.biobert_config.get('max_length', 512)
        self.device = self._determine_device()
        
        logger.info(f"Embedding config initialized with device: {self.device}")
    
    def _determine_device(self) -> str:
        """Determine the best device for model inference"""
        import torch
        
        device_config = self.biobert_config.get('device', 'auto')
        
        if device_config == 'auto':
            if torch.cuda.is_available():
                device = 'cuda'
                logger.info("Using CUDA GPU for embeddings")
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = 'mps'
                logger.info("Using MPS (Apple Silicon) for embeddings")
            else:
                device = 'cpu'
                logger.info("Using CPU for embeddings")
        else:
            device = device_config
            logger.info(f"Using configured device: {device}")
        
        return device
    
    def get_biobert_config(self) -> Dict[str, Any]:
        """Get BioBERT model configuration"""
        return {
            'model_name': self.biobert_model,
            'max_length': self.max_length,
            'device': self.device,
            'batch_size': self.biobert_config.get('batch_size', 16)
        }
    
    def get_sentence_transformer_config(self) -> Dict[str, Any]:
        """Get Sentence Transformer configuration"""
        return {
            'model_name': self.sentence_transformer_model,
            'max_length': self.sentence_transformer_config.get('max_length', 256),
            'device': self.device,
            'batch_size': self.sentence_transformer_config.get('batch_size', 32)
        }
    
    def get_embedding_dimension(self, model_type: str = 'sentence_transformer') -> int:
        """Get embedding dimension for specified model type"""
        if model_type == 'biobert':
            return 768  # Standard BERT embedding size
        elif model_type == 'sentence_transformer':
            return 512  # Standard sentence transformer size
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def supports_multilingual(self, model_type: str = 'sentence_transformer') -> bool:
        """Check if model supports multilingual text"""
        if model_type == 'sentence_transformer':
            return 'multilingual' in self.sentence_transformer_model.lower()
        elif model_type == 'biobert':
            return 'portuguese' in self.biobert_model.lower()
        return False
    
    def get_cache_dir(self) -> Path:
        """Get cache directory for models"""
        cache_dir = Path(self.performance_config.get('cache_dir', './data/cache'))
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir
    
    def validate_config(self) -> bool:
        """Validate embedding configuration"""
        try:
            # Check if required models are specified
            if not self.biobert_model or not self.sentence_transformer_model:
                logger.error("Missing model configurations")
                return False
            
            # Check batch sizes
            if self.batch_size <= 0:
                logger.error("Invalid batch size")
                return False
            
            # Check device availability
            import torch
            if self.device == 'cuda' and not torch.cuda.is_available():
                logger.warning("CUDA requested but not available, falling back to CPU")
                self.device = 'cpu'
            
            logger.info("Embedding configuration validated successfully")
            return True
            
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            return False 
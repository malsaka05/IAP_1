"""
Configuration loader for Forensic Psychiatry RAG System
Handles loading and validation of system configuration
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional
from loguru import logger
from .models import Configuration, SecurityContext


class ConfigLoader:
    """Configuration loader with validation and security features"""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        # Ensure config path is relative to project root, not current working directory
        if not Path(config_path).is_absolute():
            # Find project root (directory containing config/)
            current_file = Path(__file__).resolve()
            project_root = current_file.parent.parent.parent  # Go up from src/utils/config.py to project root
            self.config_path = project_root / config_path
        else:
            self.config_path = Path(config_path)
        self._config: Optional[Dict[str, Any]] = None
        self._validated_config: Optional[Configuration] = None
        
    def load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as file:
                self._config = yaml.safe_load(file)
            
            logger.info(f"Configuration loaded from {self.config_path}")
            return self._config
            
        except yaml.YAMLError as e:
            logger.error(f"Error parsing configuration file: {e}")
            raise
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            raise
    
    def get_database_config(self) -> Dict[str, Any]:
        """Get database configuration"""
        if not self._config:
            self.load_config()
        return self._config.get('databases', {})
    
    def get_embedding_config(self) -> Dict[str, Any]:
        """Get embedding model configuration"""
        if not self._config:
            self.load_config()
        return self._config.get('embeddings', {})
    
    def get_knowledge_graph_config(self) -> Dict[str, Any]:
        """Get knowledge graph configuration"""
        if not self._config:
            self.load_config()
        return self._config.get('knowledge_graph', {})
    
    def get_document_processing_config(self) -> Dict[str, Any]:
        """Get document processing configuration"""
        if not self._config:
            self.load_config()
        return self._config.get('document_processing', {})
    
    def get_entity_extraction_config(self) -> Dict[str, Any]:
        """Get entity extraction configuration"""
        if not self._config:
            self.load_config()
        return self._config.get('entity_extraction', {})
    
    def get_chromadb_config(self) -> Dict[str, Any]:
        """Get ChromaDB configuration"""
        if not self._config:
            self.load_config()
        return self._config.get('chromadb_collections', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration"""
        if not self._config:
            self.load_config()
        return self._config.get('logging', {})
    
    def get_performance_config(self) -> Dict[str, Any]:
        """Get performance configuration"""
        if not self._config:
            self.load_config()
        return self._config.get('performance', {})
    
    def get_security_config(self) -> Dict[str, Any]:
        """Get security configuration"""
        if not self._config:
            self.load_config()
        return self._config.get('security', {})
    
    def get_validation_config(self) -> Dict[str, Any]:
        """Get validation configuration"""
        if not self._config:
            self.load_config()
        return self._config.get('validation', {})
    
    def get_lightrag_config(self) -> Dict[str, Any]:
        """Get LightRAG configuration"""
        if not self._config:
            self.load_config()
        return self._config.get('lightrag', {})
    
    def validate_config(self) -> Configuration:
        """Validate configuration and return validated model"""
        if not self._config:
            self.load_config()
        
        try:
            # Create security context
            security_config = self.get_security_config()
            security_context = SecurityContext(
                encryption_enabled=security_config.get('encryption_enabled', True),
                audit_required=security_config.get('audit_logging', True),
                data_retention_days=security_config.get('data_retention_days', 2555)
            )
            
            # Create validated configuration
            self._validated_config = Configuration(
                security=security_context,
                max_chunk_size=self.get_performance_config().get('chunk_size', 1000),
                min_chunk_size=100,  # Default minimum
                overlap_size=50,     # Default overlap
                batch_size=self.get_performance_config().get('batch_size', 32),
                language=self.get_document_processing_config().get('portuguese', {}).get('language_code', 'pt-BR')
            )
            
            logger.info("Configuration validation successful")
            return self._validated_config
            
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            raise
    
    def setup_directories(self) -> None:
        """Create necessary directories based on configuration"""
        if not self._config:
            self.load_config()
        
        directories = [
            self.get_database_config().get('chromadb', {}).get('persist_directory', './data/embeddings/chromadb'),
            self.get_logging_config().get('file_path', './logs').replace('/forensic_rag.log', ''),
            self.get_performance_config().get('cache_dir', './data/cache'),
            './data/raw',
            './data/processed',
            './data/embeddings'
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
            logger.info(f"Directory created/verified: {directory}")
    
    def get_model_path(self, model_type: str) -> str:
        """Get model path for specific model type"""
        embedding_config = self.get_embedding_config()
        
        if model_type == 'biobert':
            return embedding_config.get('biobert', {}).get('model_name', 'neuralmind/bert-base-portuguese-cased')
        elif model_type == 'sentence_transformer':
            return embedding_config.get('sentence_transformer', {}).get('model_name', 'distiluse-base-multilingual-cased')
        elif model_type == 'ner':
            return self.get_entity_extraction_config().get('ner_model', 'pt_core_news_lg')
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def get_device_config(self) -> str:
        """Get device configuration for models"""
        embedding_config = self.get_embedding_config()
        return embedding_config.get('biobert', {}).get('device', 'auto')
    
    def is_encryption_enabled(self) -> bool:
        """Check if encryption is enabled"""
        return self.get_security_config().get('encryption_enabled', True)
    
    def get_encryption_key_path(self) -> str:
        """Get encryption key path"""
        return self.get_security_config().get('encryption_key_path', './config/encryption_key.key')
    
    def get_supported_formats(self) -> list:
        """Get supported document formats"""
        return self.get_document_processing_config().get('supported_formats', [])
    
    def get_entity_types(self) -> list:
        """Get configured entity types"""
        return self.get_knowledge_graph_config().get('entities', [])
    
    def get_relationship_types(self) -> list:
        """Get configured relationship types"""
        return self.get_knowledge_graph_config().get('relationships', [])


# Global configuration instance
config_loader = ConfigLoader()


def get_config() -> Configuration:
    """Get validated configuration"""
    return config_loader.validate_config()


def get_database_config() -> Dict[str, Any]:
    """Get database configuration"""
    return config_loader.get_database_config()


def get_embedding_config() -> Dict[str, Any]:
    """Get embedding configuration"""
    return config_loader.get_embedding_config()


def get_knowledge_graph_config() -> Dict[str, Any]:
    """Get knowledge graph configuration"""
    return config_loader.get_knowledge_graph_config()


def get_document_processing_config() -> Dict[str, Any]:
    """Get document processing configuration"""
    return config_loader.get_document_processing_config()


def get_entity_extraction_config() -> Dict[str, Any]:
    """Get entity extraction configuration"""
    return config_loader.get_entity_extraction_config()


def get_chromadb_config() -> Dict[str, Any]:
    """Get ChromaDB configuration"""
    return config_loader.get_chromadb_config()


def get_logging_config() -> Dict[str, Any]:
    """Get logging configuration"""
    return config_loader.get_logging_config()


def get_performance_config() -> Dict[str, Any]:
    """Get performance configuration"""
    return config_loader.get_performance_config()


def get_security_config() -> Dict[str, Any]:
    """Get security configuration"""
    return config_loader.get_security_config()


def get_validation_config() -> Dict[str, Any]:
    """Get validation configuration"""
    return config_loader.get_validation_config()


def get_lightrag_config() -> Dict[str, Any]:
    """Get LightRAG configuration"""
    return config_loader.get_lightrag_config()


def setup_system() -> None:
    """Setup system directories and validate configuration"""
    config_loader.setup_directories()
    config_loader.validate_config()
    logger.info("System setup completed successfully") 
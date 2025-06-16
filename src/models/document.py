from datetime import datetime
from typing import Dict, Optional
from pydantic import BaseModel, Field

class Document(BaseModel):
    """Document model for representing various types of documents"""
    id: str
    document_type: str
    content: str
    source: str
    date: datetime
    metadata: Dict = Field(default_factory=dict)
    language: Optional[str] = None
    version: Optional[str] = None
    
    class Config:
        arbitrary_types_allowed = True 
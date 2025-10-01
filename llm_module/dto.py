from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from datetime import datetime


class LLMRequest(BaseModel):
    """Data Transfer Object for LLM requests"""
    prompt: str = Field(..., description="The user prompt/message to send to the LLM")
    model: Optional[str] = Field(None, description="Specific model to use (if applicable)")
    temperature: Optional[float] = Field(0.7, description="Controls randomness (0.0-1.0)")
    max_tokens: Optional[int] = Field(1000, description="Maximum tokens in response")
    system_message: Optional[str] = Field(None, description="System prompt/instructions")
    additional_params: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Provider-specific parameters")
    
    class Config:
        json_schema_extra = {
            "example": {
                "prompt": "What is the capital of France?",
                "model": "gpt-4",
                "temperature": 0.7,
                "max_tokens": 500,
                "system_message": "You are a helpful assistant."
            }
        }


class LLMResponse(BaseModel):
    """Data Transfer Object for LLM responses"""
    content: str = Field(..., description="The generated response text")
    provider: str = Field(..., description="Name of the LLM provider used")
    model: str = Field(..., description="Specific model that generated the response")
    timestamp: datetime = Field(default_factory=datetime.now, description="When the response was generated")
    tokens_used: Optional[int] = Field(None, description="Total tokens consumed (if available)")
    finish_reason: Optional[str] = Field(None, description="Reason for completion (e.g., 'stop', 'length')")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional provider-specific metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "content": "The capital of France is Paris.",
                "provider": "OpenAI",
                "model": "gpt-4",
                "tokens_used": 15,
                "finish_reason": "stop"
            }
        }

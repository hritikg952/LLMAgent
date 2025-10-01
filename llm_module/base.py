from abc import ABC, abstractmethod
from typing import Optional, Any
from .dto import LLMRequest, LLMResponse


class BaseLLMProvider(ABC):
    """Abstract base class for all LLM providers.
    
    This class defines the contract that all LLM implementations must follow,
    enabling a plug-and-play architecture where providers can be easily swapped.
    """
    
    def __init__(self, api_key: Optional[str] = None, **kwargs: Any):
        """Initialize the LLM provider.
        
        Args:
            api_key: API key for cloud-based providers (optional for local providers)
            **kwargs: Additional provider-specific configuration
        """
        self.api_key = api_key
        self.config = kwargs
    
    @abstractmethod
    def generate_response(self, request: LLMRequest) -> LLMResponse:
        """Generate a response from the LLM.
        
        Args:
            request: LLMRequest DTO containing the prompt and parameters
            
        Returns:
            LLMResponse DTO with the generated response and metadata
            
        Raises:
            Exception: If the LLM call fails
        """
        pass
    
    @abstractmethod
    def get_provider_name(self) -> str:
        """Return the name of the provider.
        
        Returns:
            String identifier for the provider (e.g., 'OpenAI', 'Ollama')
        """
        pass
    
    def validate_request(self, request: LLMRequest) -> bool:
        """Validate the request before processing.
        
        Args:
            request: LLMRequest to validate
            
        Returns:
            True if valid, False otherwise
        """
        if not request.prompt or request.prompt.strip() == "":
            raise ValueError("Prompt cannot be empty")
        
        if request.temperature is not None and not (0.0 <= request.temperature <= 2.0):
            raise ValueError("Temperature must be between 0.0 and 2.0")
        
        if request.max_tokens is not None and request.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        
        return True

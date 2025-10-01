from typing import Optional, Dict, Any
from .base import BaseLLMProvider
from .providers import (
    OpenAIProvider,
    AnthropicProvider,
    XAIProvider,
    OllamaProvider,
    LlamaCppProvider
)


class LLMFactory:
    """Factory class for creating LLM provider instances.
    
    This implements the Factory pattern to enable plug-and-play provider switching.
    """
    
    PROVIDERS = {
        'openai': OpenAIProvider,
        'anthropic': AnthropicProvider,
        'xai': XAIProvider,
        'ollama': OllamaProvider,
        'llamacpp': LlamaCppProvider,
    }
    
    @staticmethod
    def create_provider(
        provider_name: str,
        api_key: Optional[str] = None,
        **kwargs: Any
    ) -> BaseLLMProvider:
        """Create an LLM provider instance.
        
        Args:
            provider_name: Name of the provider ('openai', 'anthropic', 'xai', 'ollama', 'llamacpp')
            api_key: API key for cloud providers (optional for local providers)
            **kwargs: Additional provider-specific configuration
            
        Returns:
            Instance of the requested provider
            
        Raises:
            ValueError: If provider_name is not supported
        """
        provider_name = provider_name.lower()
        
        if provider_name not in LLMFactory.PROVIDERS:
            available = ', '.join(LLMFactory.PROVIDERS.keys())
            raise ValueError(
                f"Unknown provider '{provider_name}'. "
                f"Available providers: {available}"
            )
        
        provider_class = LLMFactory.PROVIDERS[provider_name]
        return provider_class(api_key=api_key, **kwargs)
    
    @staticmethod
    def list_providers() -> list:
        """List all available providers.
        
        Returns:
            List of provider names
        """
        return list(LLMFactory.PROVIDERS.keys())

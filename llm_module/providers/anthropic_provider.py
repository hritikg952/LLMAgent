from anthropic import Anthropic
from ..base import BaseLLMProvider
from ..dto import LLMRequest, LLMResponse
from typing import Optional


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude provider implementation"""
    
    def __init__(self, api_key: Optional[str] = None, **kwargs):
        super().__init__(api_key, **kwargs)
        self.client = Anthropic(api_key=self.api_key)
        self.default_model = kwargs.get('model', 'claude-3-5-sonnet-20241022')
    
    def generate_response(self, request: LLMRequest) -> LLMResponse:
        """Generate response using Anthropic API"""
        self.validate_request(request)
        
        try:
            additional = request.additional_params or {}
            response = self.client.messages.create(
                model=request.model or self.default_model,
                max_tokens=request.max_tokens or 1000,
                temperature=request.temperature or 0.7,
                system=request.system_message or "",
                messages=[
                    {"role": "user", "content": request.prompt}
                ],
                **additional
            )
            
            return LLMResponse(
                content=response.content[0].text,
                provider=self.get_provider_name(),
                model=response.model,
                tokens_used=response.usage.input_tokens + response.usage.output_tokens,
                finish_reason=response.stop_reason,
                metadata={
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                }
            )
        except Exception as e:
            raise Exception(f"Anthropic API error: {str(e)}")
    
    def get_provider_name(self) -> str:
        return "Anthropic"

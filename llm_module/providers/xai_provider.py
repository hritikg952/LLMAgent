from openai import OpenAI
from ..base import BaseLLMProvider
from ..dto import LLMRequest, LLMResponse
from typing import Optional


class XAIProvider(BaseLLMProvider):
    """xAI Grok provider implementation"""
    
    def __init__(self, api_key: Optional[str] = None, **kwargs):
        super().__init__(api_key, **kwargs)
        self.client = OpenAI(
            api_key=self.api_key,
            base_url="https://api.x.ai/v1"
        )
        self.default_model = kwargs.get('model', 'grok-beta')
    
    def generate_response(self, request: LLMRequest) -> LLMResponse:
        """Generate response using xAI Grok API"""
        self.validate_request(request)
        
        messages = []
        if request.system_message:
            messages.append({"role": "system", "content": request.system_message})
        messages.append({"role": "user", "content": request.prompt})
        
        try:
            additional = request.additional_params or {}
            response = self.client.chat.completions.create(
                model=request.model or self.default_model,
                messages=messages,
                temperature=request.temperature or 0.7,
                max_tokens=request.max_tokens or 1000,
                **additional
            )
            
            return LLMResponse(
                content=response.choices[0].message.content,
                provider=self.get_provider_name(),
                model=response.model,
                tokens_used=response.usage.total_tokens if response.usage else None,
                finish_reason=response.choices[0].finish_reason,
                metadata={
                    "prompt_tokens": response.usage.prompt_tokens if response.usage else None,
                    "completion_tokens": response.usage.completion_tokens if response.usage else None,
                }
            )
        except Exception as e:
            raise Exception(f"xAI API error: {str(e)}")
    
    def get_provider_name(self) -> str:
        return "xAI"

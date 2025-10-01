import ollama
from ..base import BaseLLMProvider
from ..dto import LLMRequest, LLMResponse
from typing import Optional


class OllamaProvider(BaseLLMProvider):
    """Ollama local LLM provider implementation"""
    
    def __init__(self, api_key: Optional[str] = None, **kwargs):
        super().__init__(api_key, **kwargs)
        self.default_model = kwargs.get('model', 'llama2')
        self.host = kwargs.get('host', None)
    
    def generate_response(self, request: LLMRequest) -> LLMResponse:
        """Generate response using Ollama"""
        self.validate_request(request)
        
        try:
            additional = request.additional_params or {}
            
            if self.host:
                client = ollama.Client(host=self.host)
                response = client.chat(
                    model=request.model or self.default_model,
                    messages=[
                        {"role": "system", "content": request.system_message or "You are a helpful assistant."},
                        {"role": "user", "content": request.prompt}
                    ],
                    options={
                        "temperature": request.temperature or 0.7,
                        "num_predict": request.max_tokens or 1000,
                        **additional
                    }
                )
            else:
                response = ollama.chat(
                    model=request.model or self.default_model,
                    messages=[
                        {"role": "system", "content": request.system_message or "You are a helpful assistant."},
                        {"role": "user", "content": request.prompt}
                    ],
                    options={
                        "temperature": request.temperature or 0.7,
                        "num_predict": request.max_tokens or 1000,
                        **additional
                    }
                )
            
            return LLMResponse(
                content=response['message']['content'],
                provider=self.get_provider_name(),
                model=request.model or self.default_model,
                tokens_used=response.get('eval_count', 0) + response.get('prompt_eval_count', 0),
                finish_reason=response.get('done_reason', 'stop'),
                metadata={
                    "eval_count": response.get('eval_count'),
                    "prompt_eval_count": response.get('prompt_eval_count'),
                    "total_duration": response.get('total_duration'),
                }
            )
        except Exception as e:
            raise Exception(f"Ollama error: {str(e)}")
    
    def get_provider_name(self) -> str:
        return "Ollama"

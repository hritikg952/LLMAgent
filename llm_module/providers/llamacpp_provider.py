from llama_cpp import Llama
from ..base import BaseLLMProvider
from ..dto import LLMRequest, LLMResponse
from typing import Optional


class LlamaCppProvider(BaseLLMProvider):
    """llama.cpp local LLM provider implementation"""
    
    def __init__(self, api_key: Optional[str] = None, **kwargs):
        super().__init__(api_key, **kwargs)
        self.model_path = kwargs.get('model_path')
        if not self.model_path:
            raise ValueError("model_path is required for LlamaCppProvider")
        
        self.llm = Llama(
            model_path=self.model_path,
            n_ctx=kwargs.get('n_ctx', 2048),
            n_threads=kwargs.get('n_threads', 4),
            n_gpu_layers=kwargs.get('n_gpu_layers', 0)
        )
    
    def generate_response(self, request: LLMRequest) -> LLMResponse:
        """Generate response using llama.cpp"""
        self.validate_request(request)
        
        prompt_text = request.prompt
        if request.system_message:
            prompt_text = f"{request.system_message}\n\n{request.prompt}"
        
        try:
            additional = request.additional_params or {}
            response = self.llm(
                prompt_text,
                max_tokens=request.max_tokens or 1000,
                temperature=request.temperature or 0.7,
                stop=["\n\n"],
                echo=False,
                **additional
            )
            
            usage = response.get('usage', {})
            return LLMResponse(
                content=response.get('choices', [{}])[0].get('text', ''),
                provider=self.get_provider_name(),
                model=self.model_path.split('/')[-1],
                tokens_used=usage.get('total_tokens'),
                finish_reason=response.get('choices', [{}])[0].get('finish_reason'),
                metadata={
                    "prompt_tokens": usage.get('prompt_tokens'),
                    "completion_tokens": usage.get('completion_tokens'),
                }
            )
        except Exception as e:
            raise Exception(f"llama.cpp error: {str(e)}")
    
    def get_provider_name(self) -> str:
        return "LlamaCpp"

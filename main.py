#!/usr/bin/env python3
import os
from dotenv import load_dotenv
from llm_module.dto import LLMRequest
from llm_module.factory import LLMFactory

load_dotenv()


def main():
    print("=" * 60)
    print("LLM Module - Plug and Play Interface")
    print("=" * 60)
    print()
    
    print("Available Providers:")
    providers = LLMFactory.list_providers()
    for i, provider in enumerate(providers, 1):
        print(f"  {i}. {provider}")
    print()
    
    provider_choice = input("Select provider (name or number): ").strip().lower()
    
    if provider_choice.isdigit():
        idx = int(provider_choice) - 1
        if 0 <= idx < len(providers):
            provider_name = providers[idx]
        else:
            print("Invalid choice!")
            return
    else:
        provider_name = provider_choice
    
    print()
    
    try:
        provider_config = {}
        
        if provider_name in ['openai', 'anthropic', 'xai']:
            api_key = os.getenv(f"{provider_name.upper()}_API_KEY")
            if not api_key:
                api_key = input(f"Enter {provider_name.upper()} API key: ").strip()
            provider_config['api_key'] = api_key
            
            if provider_name == 'openai':
                provider_config['model'] = 'gpt-4o-mini'
            elif provider_name == 'anthropic':
                provider_config['model'] = 'claude-3-5-sonnet-20241022'
            elif provider_name == 'xai':
                provider_config['model'] = 'grok-beta'
        
        elif provider_name == 'ollama':
            model = input("Enter Ollama model name (default: llama2): ").strip() or 'llama2'
            provider_config['model'] = model
        
        elif provider_name == 'llamacpp':
            model_path = input("Enter path to GGUF model file: ").strip()
            if not model_path:
                print("Model path is required for llama.cpp!")
                return
            provider_config['model_path'] = model_path
        
        llm = LLMFactory.create_provider(provider_name, **provider_config)
        
        print(f"\n{llm.get_provider_name()} provider initialized successfully!")
        print("-" * 60)
        print()
        
        while True:
            prompt = input("Enter your prompt (or 'quit' to exit): ").strip()
            if prompt.lower() in ['quit', 'exit', 'q']:
                break
            
            if not prompt:
                continue
            
            request = LLMRequest(
                prompt=prompt,
                temperature=0.7,
                max_tokens=500
            )
            
            print("\nGenerating response...")
            try:
                response = llm.generate_response(request)
                
                print(f"\n[{response.provider} - {response.model}]")
                print("-" * 60)
                print(response.content)
                print("-" * 60)
                print(f"Tokens used: {response.tokens_used or 'N/A'}")
                print(f"Finish reason: {response.finish_reason}")
                print(f"Timestamp: {response.timestamp.strftime('%Y-%m-%d %H:%M:%S')}")
                print()
                
            except Exception as e:
                print(f"\nError generating response: {e}\n")
    
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()

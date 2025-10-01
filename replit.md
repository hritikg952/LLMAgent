# LLM Module - Plug and Play Interface

## Overview

This is a Python-based LLM abstraction library that provides a unified interface for interacting with multiple Large Language Model providers. The project implements a plug-and-play architecture using the Factory pattern, allowing seamless switching between different LLM providers (OpenAI, Anthropic, xAI, Ollama, and llama.cpp) without changing application code. The library uses Data Transfer Objects (DTOs) with Pydantic for type-safe request/response handling and provides a consistent API across all providers.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Core Design Pattern: Factory Pattern with Abstract Base Class

**Problem:** Need to support multiple LLM providers with different APIs while maintaining a consistent interface for the application layer.

**Solution:** Implemented a Factory pattern with an abstract base class (`BaseLLMProvider`) that defines the contract all providers must follow. The `LLMFactory` class handles provider instantiation based on string identifiers.

**Rationale:** This approach provides:
- Easy addition of new providers without modifying existing code
- Type safety through abstract method enforcement
- Consistent error handling and validation across providers
- Runtime provider switching capability

### DTO Layer with Pydantic

**Problem:** Different LLM providers have varying request/response formats and parameters.

**Solution:** Created standardized `LLMRequest` and `LLMResponse` DTOs using Pydantic for validation and serialization.

**Design decisions:**
- `LLMRequest` includes common parameters (temperature, max_tokens, system_message) plus an `additional_params` dict for provider-specific options
- `LLMResponse` captures standardized fields (content, provider, model, tokens_used) plus metadata dict for provider-specific information
- Pydantic provides automatic validation, type checking, and JSON serialization

### Provider Architecture

**Two categories of providers:**

1. **Cloud-based providers** (OpenAI, Anthropic, xAI):
   - Require API keys for authentication
   - Use official SDK clients
   - Return token usage information
   - xAI uses OpenAI's SDK with custom base_url

2. **Local providers** (Ollama, llama.cpp):
   - No API key required
   - Ollama supports optional host configuration for remote instances
   - llama.cpp requires local model file path and hardware configuration (GPU layers, context size, threads)

**Common interface methods:**
- `generate_response()`: Main method for LLM inference
- `get_provider_name()`: Returns provider identifier
- `validate_request()`: Pre-processing validation (inherited from base class)

### Module Structure

**Layered architecture:**
- `llm_module/base.py`: Abstract base class defining provider contract
- `llm_module/dto.py`: Request/response data models
- `llm_module/factory.py`: Factory for provider instantiation
- `llm_module/providers/`: Individual provider implementations
- `main.py`: Command-line interface demonstration

### Configuration Management

**Problem:** Providers need different configuration parameters and API keys.

**Solution:** 
- Environment variables for API keys (loaded via python-dotenv)
- Provider-specific kwargs passed through factory to provider constructors
- Fallback to user input if environment variables not set

### Error Handling Strategy

**Approach:** Wrap provider-specific exceptions in generic Exception with descriptive messages prefixed by provider name (e.g., "OpenAI API error: ..."). This allows calling code to handle errors uniformly while preserving debugging information.

## External Dependencies

### Required Python Packages
- **pydantic**: DTO validation and serialization
- **python-dotenv**: Environment variable management
- **openai**: OpenAI GPT and xAI Grok API client
- **anthropic**: Claude API client
- **ollama**: Ollama local LLM client
- **llama-cpp-python**: llama.cpp Python bindings for local model inference

### External Services

**Cloud LLM Providers:**
- **OpenAI API**: Requires API key, default model 'gpt-4o-mini'
- **Anthropic API**: Requires API key, default model 'claude-3-5-sonnet-20241022'
- **xAI API**: Requires API key, uses OpenAI-compatible endpoint at 'https://api.x.ai/v1', default model 'grok-beta'

**Local LLM Services:**
- **Ollama**: Expects Ollama service running locally or at specified host
- **llama.cpp**: Requires local GGUF model files

### Environment Variables
- `OPENAI_API_KEY`: OpenAI authentication
- `ANTHROPIC_API_KEY`: Anthropic authentication
- `XAI_API_KEY`: xAI authentication
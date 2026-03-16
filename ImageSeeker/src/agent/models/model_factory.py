"""
Factory function for creating LangChain chat model instances from model specifications.
Support:
    - openai
    - anthropic
    - google
    - qwen (OpenAI-compatible API)
    - zai (ZhipuAI API)
"""

import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, BaseMessageChunk
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import _convert_delta_to_message_chunk
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI


def _convert_delta_with_reasoning(
    _dict: Mapping[str, Any], default_class: type[BaseMessageChunk]
) -> BaseMessageChunk:
    """Like _convert_delta_to_message_chunk but also captures reasoning_content."""
    chunk = _convert_delta_to_message_chunk(_dict, default_class)
    reasoning = _dict.get("reasoning_content")
    if reasoning and isinstance(chunk, AIMessageChunk):
        chunk.additional_kwargs["reasoning_content"] = reasoning
    return chunk


class ChatOpenAIWithReasoning(ChatOpenAI):
    """ChatOpenAI subclass that captures reasoning_content from extended thinking models."""

    def _convert_chunk_to_generation_chunk(self, chunk, default_chunk_class, base_generation_info):
        import langchain_openai.chat_models.base as _base
        _orig = _base._convert_delta_to_message_chunk
        _base._convert_delta_to_message_chunk = _convert_delta_with_reasoning
        try:
            return super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        finally:
            _base._convert_delta_to_message_chunk = _orig


@dataclass
class ModelConfig:
    """Configuration for a language model."""
    
    provider: str
    """Model provider (e.g., 'openai')"""
    
    model_name: str
    """Model name/identifier (e.g., 'gpt-4o')"""
    
    generation_config: dict = field(default_factory=dict)
    """Generation configuration dictionary (default: empty dict)"""


def parse_model_spec(model_spec: str, generation_config: dict = None) -> ModelConfig:
    """
    Parse a model specification string into a ModelConfig object.
    """
    if "/" not in model_spec:
        raise ValueError(
            f"Invalid model specification: '{model_spec}'. "
            f"Expected format: 'provider/model-name' (e.g., 'openai/gpt-4o')"
        )
    
    parts = model_spec.split("/", 1)  # Split on first "/" only
    if len(parts) != 2:
        raise ValueError(
            f"Invalid model specification: '{model_spec}'. "
            f"Expected format: 'provider/model-name'"
        )
    
    provider, model_name = parts
    
    if not provider or not model_name:
        raise ValueError(
            f"Invalid model specification: '{model_spec}'. "
            f"Both provider and model name must be non-empty"
        )
    
    if generation_config is None:
        generation_config = {}
    
    return ModelConfig(
        provider=provider,
        model_name=model_name,
        generation_config=generation_config
    )


def create_model(model_spec: str, generation_config: dict = None) -> BaseChatModel:
    """
    Create a LangChain chat model from a model specification string.
    
    Args:
        model_spec: Model specification in format "provider/model-name"
        generation_config: Generation configuration dictionary (default: None)
    
    Returns:
        A LangChain BaseChatModel instance
    """
    # Parse the model specification
    config = parse_model_spec(model_spec, generation_config=generation_config)
    
    provider = config.provider.lower()
    
    # Route to appropriate provider
    if provider == "openai":
        return _create_openai_model(config)
    elif provider == "anthropic":
        return _create_anthropic_model(config)
    elif provider == "google":
        return _create_google_model(config)
    elif provider == "qwen":
        return _create_qwen_api_model(config)
    elif provider == "zai":
        return _create_zai_api_model(config)
    else:
        raise ValueError(f"Unsupported provider: {provider}")


def _create_openai_model(config: ModelConfig) -> BaseChatModel:
    """
    Create an OpenAI chat model using langchain_openai.ChatOpenAI.
    Reads OPENAI_API_KEY from environment variable.
    Optionally reads OPENAI_BASE_URL for custom endpoints.
    """
    # Check for API key
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY environment variable is required for OpenAI models. "
            "Please set it before using OpenAI models."
        )
    
    # Check for base URL
    base_url = os.getenv("OPENAI_BASE_URL")
    if not base_url:
        base_url = "https://api.openai.com/v1"
    
    # Create model with optional base_url
    model_kwargs = {
        "model": config.model_name,
        "api_key": api_key,
        "base_url": base_url,
        **config.generation_config
    }
    
    return ChatOpenAIWithReasoning(**model_kwargs)


def _create_anthropic_model(config: ModelConfig) -> BaseChatModel:
    """
    Create an Anthropic Claude chat model using langchain_anthropic.ChatAnthropic.
    Reads ANTHROPIC_API_KEY from environment variable.
    """
    # Check for API key
    api_key = os.getenv("ANTHROPIC_API_KEY") 
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY environment variable is required for Anthropic models. "
            "Please set it before using Anthropic models."
        )
    
    # Check for base URL
    base_url = os.getenv("ANTHROPIC_BASE_URL")
    if not base_url:
        base_url = "https://api.anthropic.com/v1"
    
    # Create model with optional base_url
    model_kwargs = {
        "model": config.model_name,
        "api_key": api_key,
        "base_url": base_url,
        **config.generation_config
    }
    return ChatAnthropic(**model_kwargs)


def _create_google_model(config: ModelConfig) -> BaseChatModel:
    """
    Create a Google Gemini chat model using langchain_google_genai.ChatGoogleGenerativeAI.
    Reads GOOGLE_API_KEY from environment variable.
    """
    # Check for API key
    api_key = os.getenv("GOOGLE_API_KEY") 
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY environment variable is required for Google models. "
            "Please set it before using Google models."
        )
    
    # Check for base URL
    base_url = os.getenv("GOOGLE_BASE_URL")
    if not base_url:
        base_url = "https://api.google.com/v1"
    
    # Create model with optional base_url and max_output_tokens
    model_kwargs = {
        "model": config.model_name,
        "google_api_key": api_key,
        "base_url": base_url,
        "max_output_tokens": 32768,
        **config.generation_config
    }
    return ChatGoogleGenerativeAI(**model_kwargs)


def _create_qwen_api_model(config: ModelConfig) -> BaseChatModel:
    """
    Create a Qwen chat model using OpenAI-compatible API via langchain_openai.ChatOpenAI.
    """
    # Check for API key (try QWEN_API_KEY first, then fallback to OPENAI_API_KEY)
    api_key = os.getenv("QWEN_API_KEY")
    if not api_key:
        raise ValueError(
            "QWEN_API_KEY environment variable is required for Qwen models. "
            "Please set it before using Qwen models."
        )
    
    # Check for base URL (try QWEN_BASE_URL first, then fallback to OPENAI_BASE_URL)
    base_url = os.getenv("QWEN_BASE_URL")
    if not base_url:
        raise ValueError(
            "QWEN_BASE_URL environment variable is required for Qwen models. "
            "Please set it before using Qwen models."
        )
    
    # Create model with optional base_url
    model_kwargs = {
        "model": config.model_name,
        "api_key": api_key,
        "base_url": base_url,
        **config.generation_config
    }
    
    return ChatOpenAI(**model_kwargs)


def _create_zai_api_model(config: ModelConfig) -> BaseChatModel:
    """
    Create a Zai (ZhipuAI) chat model using OpenAI-compatible API via langchain_openai.ChatOpenAI.
    Reads ZAI_API_KEY and ZAI_BASE_URL from environment variables.
    """
    # Check for API key
    api_key = os.getenv("ZAI_API_KEY")
    if not api_key:
        raise ValueError(
            "ZAI_API_KEY environment variable is required for Zai models. "
            "Please set it before using Zai models."
        )
    
    # Check for base URL
    base_url = os.getenv("ZAI_BASE_URL")
    if not base_url:
        raise ValueError(
            "ZAI_BASE_URL environment variable is required for Zai models. "
            "Please set it before using Zai models."
        )
    
    # Prepare extra_body for Zai models (e.g., thinking mode)
    model_name = config.model_name.lower()
    extra_body = {"thinking": {"type": "enabled"}}
    gen_config = config.generation_config.copy()
    if "extra_body" in gen_config:
        user_extra_body = gen_config.pop("extra_body")
        if isinstance(user_extra_body, dict):
            extra_body.update(user_extra_body)
    
    # Create model kwargs
    model_kwargs = {
        "model": model_name,
        "openai_api_key": api_key,
        "openai_api_base": base_url,
        "extra_body": extra_body,
        **gen_config
    }
    
    return ChatOpenAI(**model_kwargs)

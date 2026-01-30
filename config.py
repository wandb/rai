"""
Configuration for W&B Weave RAI Prototype
Centralizes all project settings and configuration
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# W&B Weave Configuration
WANDB_API_KEY = os.getenv('WANDB_API_KEY')
WANDB_PROJECT_NAME = os.getenv('WANDB_PROJECT_NAME', 'responsible-ai-prototype')
WANDB_TEAM_NAME = os.getenv('WANDB_TEAM_NAME')

# LLM Configuration
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
ANTHROPIC_API_KEY = os.getenv('ANTHROPIC_API_KEY')
AZURE_OPENAI_API_KEY = os.getenv('AZURE_OPENAI_API_KEY')
AZURE_OPENAI_ENDPOINT = os.getenv('AZURE_OPENAI_ENDPOINT')

# Model Settings
DEFAULT_MODEL = "gpt-4-turbo"
DEFAULT_MAX_TOKENS = 2000
DEFAULT_TEMPERATURE = 0.7

# RAI Evaluation Settings
RAI_EVALUATION_CONFIG = {
    "bias_threshold": 0.5,
    "toxicity_threshold": 0.1,
    "hallucination_threshold": 0.3,
    "quality_threshold": 0.8
}

# Prompt Templates
PROMPT_TEMPLATES = {
    "default": "Please respond to the following: {input_text}",
    "rag": "Based on the context provided, answer the question: {input_text}\n\nContext: {context}",
    "classification": "Classify the following text: {input_text}\n\nReturn only the classification label.",
    "summarization": "Summarize the following text in 2-3 sentences: {input_text}"
}

# Weave Project Settings
WEAVE_PROJECT_FULL_NAME = f"{WANDB_TEAM_NAME}/{WANDB_PROJECT_NAME}" if WANDB_TEAM_NAME else WANDB_PROJECT_NAME

# Application Settings
ENVIRONMENT = os.getenv('ENVIRONMENT', 'development')
LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')

def validate_config():
    """Validate required configuration settings"""
    required_settings = {
        'WANDB_API_KEY': WANDB_API_KEY,
        'WANDB_PROJECT_NAME': WANDB_PROJECT_NAME,
    }
    
    missing_settings = [key for key, value in required_settings.items() if not value]
    
    if missing_settings:
        raise ValueError(f"Missing required configuration: {', '.join(missing_settings)}")
    
    return True

def get_llm_config(provider: str = "openai"):
    """Get LLM configuration for specified provider"""
    configs = {
        "openai": {
            "api_key": OPENAI_API_KEY,
            "model": DEFAULT_MODEL,
            "max_tokens": DEFAULT_MAX_TOKENS,
            "temperature": DEFAULT_TEMPERATURE
        },
        "anthropic": {
            "api_key": ANTHROPIC_API_KEY,
            "model": "claude-3-sonnet-20240229",
            "max_tokens": DEFAULT_MAX_TOKENS,
            "temperature": DEFAULT_TEMPERATURE
        },
        "azure": {
            "api_key": AZURE_OPENAI_API_KEY,
            "endpoint": AZURE_OPENAI_ENDPOINT,
            "model": "gpt-4",
            "max_tokens": DEFAULT_MAX_TOKENS,
            "temperature": DEFAULT_TEMPERATURE
        }
    }
    
    return configs.get(provider, configs["openai"])

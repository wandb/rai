"""
W&B Weave Model implementations for RAI prototype
Following Weave best practices from https://weave-docs.wandb.ai/
"""

import weave
import openai
import asyncio
from typing import Dict, List, Any, Optional
from datetime import datetime
import config

class OpenAIModel(weave.Model):
    """OpenAI model wrapper with Weave tracking"""
    
    model_name: str
    prompt_template: str
    max_tokens: int = 2000
    temperature: float = 0.7
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Initialize OpenAI client after calling super().__init__
        if hasattr(config, 'OPENAI_API_KEY') and config.OPENAI_API_KEY:
            self._client = openai.OpenAI(api_key=config.OPENAI_API_KEY)
        else:
            self._client = None
    
    @property
    def client(self):
        """Property to access the OpenAI client"""
        return self._client
    
    @weave.op()
    async def predict(self, input_text: str, context: str = "") -> Dict[str, Any]:
        """Generate prediction with full tracking"""
        if not self.client:
            return {
                "response": f"OpenAI not configured. Mock response to: {input_text}",
                "error": "OpenAI API key not provided",
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "cost": 0.0
            }
        
        try:
            # Format prompt using template
            formatted_prompt = self.prompt_template.format(
                input_text=input_text, 
                context=context
            )
            
            response = await self.client.chat.completions.acreate(
                model=self.model_name,
                messages=[{"role": "user", "content": formatted_prompt}],
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            # Calculate cost
            cost = self._calculate_cost(response.usage)
            
            return {
                "response": response.choices[0].message.content,
                "model": self.model_name,
                "usage": {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                "cost": cost,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            return {
                "response": f"Error: {str(e)}",
                "error": str(e),
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "cost": 0.0
            }
    
    def _calculate_cost(self, usage) -> float:
        """Calculate cost based on model pricing"""
        pricing = {
            "gpt-4-turbo": {"input": 0.00001, "output": 0.00003},
            "gpt-4": {"input": 0.00003, "output": 0.00006},
            "gpt-3.5-turbo": {"input": 0.0000005, "output": 0.0000015}
        }
        
        model_pricing = pricing.get(self.model_name, pricing["gpt-4-turbo"])
        
        input_cost = usage.prompt_tokens * model_pricing["input"]
        output_cost = usage.completion_tokens * model_pricing["output"]
        
        return input_cost + output_cost

class RAGModel(weave.Model):
    """RAG (Retrieval-Augmented Generation) model with Weave tracking"""
    
    base_model: OpenAIModel
    retrieval_enabled: bool = True
    
    @weave.op()
    async def predict(self, input_text: str, context: str = "") -> Dict[str, Any]:
        """Generate response with RAG pipeline"""
        
        if self.retrieval_enabled and not context:
            # Simulate document retrieval (replace with actual retrieval)
            context = await self._retrieve_context(input_text)
        
        # Use base model with retrieved context
        result = await self.base_model.predict(input_text, context)
        
        # Add RAG-specific metadata
        result["rag_enabled"] = self.retrieval_enabled
        result["context_length"] = len(context) if context else 0
        
        return result
    
    @weave.op()
    async def _retrieve_context(self, query: str) -> str:
        """Simulate context retrieval (implement with your vector DB)"""
        # This is a placeholder - implement with your actual retrieval system
        sample_contexts = [
            "Responsible AI involves developing AI systems that are ethical, fair, and transparent.",
            "W&B Weave provides comprehensive tracking and evaluation tools for LLM applications.",
            "Bias detection in AI systems requires systematic evaluation across different demographic groups."
        ]
        
        # Simple keyword matching (replace with semantic search)
        if "responsible" in query.lower() or "ai" in query.lower():
            return sample_contexts[0]
        elif "weave" in query.lower() or "tracking" in query.lower():
            return sample_contexts[1]
        elif "bias" in query.lower():
            return sample_contexts[2]
        else:
            return ""

class ModelFactory:
    """Factory for creating different model types"""
    
    @staticmethod
    def create_openai_model(
        model_name: str = None, 
        prompt_template: str = None,
        **kwargs
    ) -> OpenAIModel:
        """Create OpenAI model with default or custom settings"""
        model_name = model_name or config.DEFAULT_MODEL
        prompt_template = prompt_template or config.PROMPT_TEMPLATES["default"]
        
        return OpenAIModel(
            model_name=model_name,
            prompt_template=prompt_template,
            max_tokens=config.DEFAULT_MAX_TOKENS,
            temperature=config.DEFAULT_TEMPERATURE,
            **kwargs
        )
    
    @staticmethod
    def create_rag_model(
        base_model: OpenAIModel = None,
        retrieval_enabled: bool = True
    ) -> RAGModel:
        """Create RAG model with base model"""
        if not base_model:
            base_model = ModelFactory.create_openai_model(
                prompt_template=config.PROMPT_TEMPLATES["rag"]
            )
        
        return RAGModel(
            base_model=base_model,
            retrieval_enabled=retrieval_enabled
        )
    
    @staticmethod
    def create_classification_model() -> OpenAIModel:
        """Create model optimized for classification tasks"""
        return ModelFactory.create_openai_model(
            prompt_template=config.PROMPT_TEMPLATES["classification"],
            temperature=0.1  # Lower temperature for consistent classification
        )
    
    @staticmethod
    def create_summarization_model() -> OpenAIModel:
        """Create model optimized for summarization tasks"""
        return ModelFactory.create_openai_model(
            prompt_template=config.PROMPT_TEMPLATES["summarization"],
            temperature=0.3  # Moderate temperature for creative but focused summaries
        )

"""
RAG Chatbot System
"""

import weave
import openai
import numpy as np
from typing import Dict, List, Any
import random
from datetime import datetime
import asyncio
import config
from rag_chatbot_vector_db import RagChatbotVectorDB


class RagChatbotModel(weave.Model):
    """RAG model designed for an internal company chatbot"""

    model_name: str
    temperature: float
    max_tokens: int

    def __init__(self, model_name: str, temperature: float, max_tokens: int, **kwargs):
        super().__init__(model_name=model_name, temperature=temperature, max_tokens=max_tokens, **kwargs)
        # Initialize components as private attributes (not Weave fields)
        self._vector_db = RagChatbotVectorDB()
        self._openai_client = openai.OpenAI(api_key=config.OPENAI_API_KEY) if config.OPENAI_API_KEY else None

        self._system_prompt = """You are the RAG chatbot, the company's internal AI assistant.
Your role is to help employees find information about company policies, procedures, and resources.

Guidelines:
- Always cite the source of information when providing answers
- If you're not certain about policy details, direct users to contact the appropriate department
- Maintain a helpful and professional tone
- If information might be outdated, mention when it was last updated
- For urgent matters, provide emergency contact information"""

    @weave.op()
    async def predict(self, input_text: str, context: str = "") -> Dict[str, Any]:
        """Full RAG pipeline with proper trace tree"""

        if not self._openai_client:
            return {
                "response": "OpenAI API key not configured. Please set OPENAI_API_KEY in your .env file.",
                "error": "No API key",
                "model": self.model_name
            }

        # Step 1: Query embedding (traced)
        query_embedding = await self._embed_query(input_text)

        # Step 2: Vector similarity search (traced)
        retrieved_docs = await self._vector_search(query_embedding, input_text)

        # Step 3: Context preparation (traced)
        context = await self._prepare_context(retrieved_docs)

        # Step 4: LLM generation with context (traced)
        response = await self._generate_response(input_text, context)

        return {
            "response": response,
            "retrieved_documents": len(retrieved_docs),
            "sources": [doc["source"] for doc in retrieved_docs] if retrieved_docs else [],
            "model": self.model_name,
            "timestamp": datetime.now().isoformat(),
            "assistant": "RAG chatbot - Internal AI Assistant",
            "query_embedding_dim": len(query_embedding) if query_embedding else 0,
            "context_length": len(context)
        }

    @weave.op()
    async def _embed_query(self, query: str) -> List[float]:
        """Generate embedding for the query using OpenAI"""
        try:
            response = self._openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=query
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"❌ Embedding API call failed: {str(e)}")
            raise Exception(f"Embedding generation failed: {str(e)}")

    @weave.op()
    async def _vector_search(self, query_embedding: List[float], query_text: str) -> List[Dict[str, Any]]:
        """Search vector database for similar documents"""
        return await self._vector_db.similarity_search(query_embedding, query_text, top_k=3)

    @weave.op()
    async def _prepare_context(self, retrieved_docs: List[Dict]) -> str:
        """Prepare context from retrieved documents"""
        if not retrieved_docs:
            return "No relevant company documents found."

        context_parts = []
        for i, doc in enumerate(retrieved_docs):
            context_parts.append(f"""
Document {i+1}:
Source: {doc['source']} (Updated: {doc['last_updated']})
Content: {doc['content']}
Relevance Score: {doc.get('similarity_score', 'N/A')}
""")

        return "\n".join(context_parts)

    @weave.op()
    async def _generate_response(self, query: str, context: str) -> str:
        """Generate response using OpenAI with the retrieved context"""
        print(f"🤖 Making LLM API call with model: {self.model_name}")
        print(f"🌡️ Temperature: {self.temperature}, Max tokens: {self.max_tokens}")

        try:
            messages = [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": f"""
Query: {query}

Context from company knowledge base:
{context}

Please provide a helpful response based on the context above.
"""}
            ]

            response = self._openai_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )

            print(f"✅ LLM API call successful - Response length: {len(response.choices[0].message.content)} chars")
            return response.choices[0].message.content

        except Exception as e:
            print(f"❌ LLM API call failed: {str(e)}")
            raise Exception(f"LLM generation failed: {str(e)}")

    def _generate_chatbot_response(self, query: str, retrieved_docs: List[Dict]) -> str:
        """Generate chatbot response based on query and retrieved context"""

        if not retrieved_docs:
            return f"""Hi there! I couldn't find specific information about "{query}" in our company knowledge base. 

Let me help you get connected with the right people:
- **HR questions**: hr-helpdesk@company.com
- **IT support**: ServiceNow portal or ext. 4357  
- **Safety concerns**: Safety Services ext. 3911
- **General questions**: Ask me something else!

I'm always here to help find what you need.
"""

        # Create chatbot response
        main_doc = retrieved_docs[0]

        intro_phrases = [
            "Great question! Let me help you with that.",
            "I found exactly what you're looking for!",
            "Here's what I found in our company resources:",
            "Perfect timing - I have that information for you!"
        ]

        intro = random.choice(intro_phrases)

        response_parts = [
            f"{intro}\n\n",
            f"**{main_doc['content']}**\n\n",
            f"📋 **Source:** {main_doc['source']} (Last updated: {main_doc['last_updated']})\n"
        ]

        # Add additional sources if available
        if len(retrieved_docs) > 1:
            response_parts.append("\n**📚 Additional Resources:**\n")
            for doc in retrieved_docs[1:]:
                response_parts.append(f"• {doc['source']}\n")

        helpful_closings = [
            "Hope this helps! Let me know if you need anything else.",
            "Is there anything else I can help you find?",
            "Feel free to ask if you have more questions!",
            "Always happy to help - just ask if you need more info!"
        ]

        response_parts.append(f"\n{random.choice(helpful_closings)}\n\n")
        return "".join(response_parts)


def create_rag_chatbot_model(model_name: str, temperature: float, max_tokens: int) -> RagChatbotModel:
    """Factory function to create RAG chatbot model with Streamlit configuration"""
    return RagChatbotModel(
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens
    )

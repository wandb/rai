"""
Vector Database for RAG Chatbot System
This uses actual OpenAI embeddings and cosine similarity search
Note: In production, you'd use Pinecone, Weaviate, Chroma, or similar
"""

import weave
import numpy as np
import openai
from typing import Dict, List, Any
import random
from datetime import datetime
import config


class RagChatbotVectorDB:
    """REAL vector database using OpenAI embeddings for company documents"""

    def __init__(self):
        self._openai_client = openai.OpenAI(api_key=config.OPENAI_API_KEY) if config.OPENAI_API_KEY else None

        # Document content (embeddings computed on-demand with real API)
        self.documents = {
            "hr_remote_work": {
                "content": "The company supports flexible work arrangements. Employees can work remotely up to 3 days per week with manager approval. Remote work must be documented in Workday and requires secure VPN connection.",
                "source": "HR Policy Manual Section 3.2",
                "last_updated": "2024-01-15",
                "category": "hr_policies",
                "embedding": None  # Computed on-demand
            },
            "hr_time_off": {
                "content": "Vacation requests must be submitted through Workday at least 2 weeks in advance. Sick leave can be used for personal illness or family care. Emergency time off should be reported to your manager within 24 hours.",
                "source": "Employee Handbook - Time Off Policy",
                "last_updated": "2024-02-01",
                "category": "hr_policies",
                "embedding": None
            },
            "hr_benefits": {
                "content": "The company offers comprehensive benefits including medical, dental, vision insurance, 401k matching up to 6%, life insurance, and wellness programs. Open enrollment occurs annually in November.",
                "source": "Benefits Guide 2024",
                "last_updated": "2024-01-01",
                "category": "hr_policies",
                "embedding": None
            },
            "it_help_desk": {
                "content": "For IT support, contact the Service Desk at extension 4357 or submit a ticket through ServiceNow. Emergency issues should call 1-800-HELP-IT. Common issues include password resets, software installation, and equipment requests.",
                "source": "IT Support Guide",
                "last_updated": "2024-03-01",
                "category": "it_support",
                "embedding": None
            },
            "it_software": {
                "content": "Software access requests must be approved by your manager and submitted through ServiceNow. Standard business applications are available through the Software Center. Specialized software requires business justification.",
                "source": "IT Security Policy",
                "last_updated": "2024-02-15",
                "category": "it_support",
                "embedding": None
            },
            "safety_lab": {
                "content": "All laboratory personnel must complete annual safety training. Wear appropriate PPE including safety glasses, lab coats, and closed-toe shoes. Report any incidents immediately to Safety Services at extension 3911.",
                "source": "Laboratory Safety Manual",
                "last_updated": "2024-01-10",
                "category": "safety_protocols",
                "embedding": None
            },
            "safety_emergency": {
                "content": "In case of emergency, evacuate using designated routes. Assembly points are marked with green signs. Do not use elevators during evacuation. Report to your floor warden and wait for further instructions.",
                "source": "Emergency Response Plan",
                "last_updated": "2024-02-20",
                "category": "safety_protocols",
                "embedding": None
            },
            "finance_expenses": {
                "content": "Submit expense reports through Concur within 30 days of incurring expenses. Receipts required for expenses over $25. Meal per diems vary by location - check travel policy for current rates.",
                "source": "Expense Management Policy",
                "last_updated": "2024-01-20",
                "category": "finance",
                "embedding": None
            },
            "finance_purchase": {
                "content": "Purchase orders must be approved in SAP by authorized personnel. Orders over $5,000 require additional approvals. Emergency purchases require retroactive PO within 48 hours.",
                "source": "Procurement Guidelines",
                "last_updated": "2024-02-10",
                "category": "finance",
                "embedding": None
            }
        }

    @weave.op()
    async def _get_document_embedding(self, doc_id: str) -> List[float]:
        """Get or compute embedding for a document using real OpenAI API"""
        doc = self.documents.get(doc_id)
        if not doc:
            raise Exception(f"Document {doc_id} not found")

        # If embedding already computed, return it
        if doc["embedding"] is not None:
            return doc["embedding"]

        # Compute embedding using OpenAI API
        if not self._openai_client:
            raise Exception("OpenAI API key not configured")

        try:
            print(f"🔤 Computing embedding for document: {doc_id}")
            response = self._openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=doc["content"]
            )

            embedding = response.data[0].embedding
            # Cache the embedding
            self.documents[doc_id]["embedding"] = embedding
            print(f"✅ Embedding computed for {doc_id} - Dimension: {len(embedding)}")

            return embedding

        except Exception as e:
            print(f"❌ Failed to compute embedding for {doc_id}: {str(e)}")
            raise Exception(f"Embedding computation failed for {doc_id}: {str(e)}")

    @weave.op()
    async def similarity_search(self, query_embedding: List[float], query_text: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Perform REAL similarity search using OpenAI embeddings"""

        if not query_embedding:
            raise Exception("Query embedding is required")

        if not self._openai_client:
            raise Exception("OpenAI API key not configured for vector database")

        print(f"🔍 Starting vector similarity search for query: '{query_text[:50]}...'")
        similarities = []

        # Calculate cosine similarity with each document (using real embeddings)
        for doc_id, doc_data in self.documents.items():
            try:
                # Get or compute document embedding using real OpenAI API
                doc_embedding = await self._get_document_embedding(doc_id)

                # Calculate real cosine similarity
                similarity = self._cosine_similarity(query_embedding, doc_embedding)

                similarities.append({
                    "doc_id": doc_id,
                    "similarity_score": similarity,
                    "content": doc_data["content"],
                    "source": doc_data["source"],
                    "last_updated": doc_data["last_updated"],
                    "category": doc_data["category"]
                })

                print(f"📄 {doc_id}: similarity = {similarity:.4f}")

            except Exception as e:
                print(f"❌ Error processing document {doc_id}: {str(e)}")
                # Continue with other documents
                continue

        # Sort by similarity score and return top_k
        similarities.sort(key=lambda x: x["similarity_score"], reverse=True)
        top_results = similarities[:top_k]

        print(f"✅ Vector search complete - Top {len(top_results)} documents retrieved")
        for i, result in enumerate(top_results):
            print(f"  {i+1}. {result['doc_id']} (score: {result['similarity_score']:.4f})")

        return top_results

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        vec1_np = np.array(vec1)
        vec2_np = np.array(vec2)

        dot_product = np.dot(vec1_np, vec2_np)
        norm1 = np.linalg.norm(vec1_np)
        norm2 = np.linalg.norm(vec2_np)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def _keyword_similarity_boost(self, query: str, content: str) -> float:
        """Add keyword-based similarity boost for better demo results"""
        query_words = set(query.lower().split())
        content_words = set(content.lower().split())

        # Calculate word overlap
        overlap = len(query_words.intersection(content_words))
        total_query_words = len(query_words)

        if total_query_words == 0:
            return 0.0

        # Return boost between 0 and 0.3
        return min(overlap / total_query_words * 0.3, 0.3)

    @weave.op()
    async def add_document(self, doc_id: str, content: str, metadata: Dict[str, Any]) -> bool:
        """Add a new document to the vector database with real embedding computation"""

        self.documents[doc_id] = {
            "content": content,
            "embedding": None,  # Will be computed on-demand
            **metadata
        }

        print(f"📄 Added document {doc_id} to vector database")
        return True

    @weave.op()
    async def get_database_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector database"""
        categories = {}
        embeddings_computed = 0

        for doc_data in self.documents.values():
            category = doc_data.get("category", "unknown")
            categories[category] = categories.get(category, 0) + 1
            if doc_data.get("embedding") is not None:
                embeddings_computed += 1

        return {
            "total_documents": len(self.documents),
            "embeddings_computed": embeddings_computed,
            "categories": categories,
            "embedding_dimension": 1536,
            "embedding_model": "text-embedding-3-small",
            "last_updated": datetime.now().isoformat()
        }

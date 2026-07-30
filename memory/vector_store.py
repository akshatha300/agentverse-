from typing import Any

import numpy as np

import config

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from google import genai
except ImportError:
    genai = None


class VectorStore:
    """Manages dense semantic vector embeddings and cosine similarity search."""

    def __init__(self):
        self.embedding_model = config.EMBEDDING_MODEL

    def get_embedding(self, text: str) -> list[float]:
        """Generates embedding vector for input text."""
        text = text or ""
        # Try OpenAI Embeddings
        if config.OPENAI_API_KEY and OpenAI is not None:
            try:
                client = OpenAI(api_key=config.OPENAI_API_KEY)
                res = client.embeddings.create(
                    model=config.EMBEDDING_MODEL,
                    input=text[:2000]
                )
                return res.data[0].embedding
            except Exception as e:
                print(f"OpenAI Embedding error: {e}")

        # Try Gemini Embeddings
        if config.GEMINI_API_KEY and genai is not None:
            try:
                client = genai.Client(api_key=config.GEMINI_API_KEY)
                res = client.models.embed_content(
                    model="text-embedding-004",
                    contents=text[:2000]
                )
                emb = getattr(res, "embedding", None)
                if emb is not None:
                    if hasattr(emb, "values"):
                        return list(emb.values)
                    return list(emb)
            except Exception as e:
                print(f"Gemini Embedding error: {e}")

        # Fallback local pseudo-embedding (hash-based normalized vector for
        # fallback)
        np.random.seed(abs(hash(text[:100])) % (2**32))
        dummy = np.random.randn(384)
        norm = np.linalg.norm(dummy)
        return (dummy / norm).tolist()

    @staticmethod
    def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        a = np.array(vec_a)
        b = np.array(vec_b)
        if len(a) != len(b):
            # Pad or trim if dimensions differ
            min_dim = min(len(a), len(b))
            a, b = a[:min_dim], b[:min_dim]
        denom = (np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def search_vector_similarity(
        self,
        query_text: str,
        chunks: list[dict[str, Any]],
        limit: int = 10
    ) -> list[dict[str, Any]]:
        """Searches chunks by cosine similarity to query embedding."""
        query_vector = self.get_embedding(query_text)
        scored_results = []

        for chunk in chunks:
            chunk_vector = chunk.get("embedding")
            if not chunk_vector:
                # Generate on the fly if missing
                chunk_vector = self.get_embedding(chunk["content"])
                chunk["embedding"] = chunk_vector

            sim = self.cosine_similarity(query_vector, chunk_vector)
            scored_results.append({
                "record_id": chunk["record_id"],
                "doc_id": chunk["doc_id"],
                "content": chunk["content"],
                "metadata": chunk["metadata"],
                "similarity_score": sim
            })

        scored_results.sort(key=lambda x: x["similarity_score"], reverse=True)
        return scored_results[:limit]

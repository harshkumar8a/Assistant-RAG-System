"""
src/retrieval/retriever.py

Handles query embedding, vector search, and optional reranking.
Returns parent-level text chunks (extracted from child chunk metadata)
to provide richer context for generation.
"""

import logging
from typing import List, Dict, Any, Optional

from src.interfaces import Embedder, VectorStore, Reranker
from src.embedding.ollama_embedder import OllamaEmbedder
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.reranker import CrossEncoderReranker
from src.constants import TOP_K_RETRIEVAL, TOP_K_RERANK
import os
from langsmith import traceable

logger = logging.getLogger(__name__)

@traceable(name="Retriver Function", project_name = "financials-rag")
class Retriever:
    """
    Retrieves relevant chunks for a query.
    
    Steps:
    1. Embed query using the embedder.
    2. Retrieve top‑K child chunks from vector store.
    3. (Optional) Rerank using cross‑encoder.
    4. Extract parent text from each chunk's metadata.
    5. Return deduplicated parent-level chunks.
    """

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        vector_store: Optional[VectorStore] = None,
        reranker: Optional[Reranker] = None,
        top_k_initial: int = TOP_K_RETRIEVAL,
        top_k_final: int = TOP_K_RERANK,
        use_reranker: bool = True
    ):
        """
        Args:
            embedder: Embedder instance (default OllamaEmbedder)
            vector_store: VectorStore instance (default ChromaVectorStore)
            reranker: Reranker instance (default CrossEncoderReranker)
            top_k_initial: Number of chunks to retrieve before reranking
            top_k_final: Number of chunks to return after reranking
            use_reranker: Whether to apply reranking
        """
        self.embedder = embedder or OllamaEmbedder()
        self.vector_store = vector_store or ChromaVectorStore()
        self.reranker = reranker or CrossEncoderReranker()
        self.top_k_initial = top_k_initial
        self.top_k_final = top_k_final
        self.use_reranker = use_reranker

    def _extract_parent_documents(self, chunks: List[Dict]) -> List[Dict]:
        """
        Convert child chunks into parent-level documents.
        Uses the 'parent_text' stored in metadata.
        Deduplicates identical parent texts efficiently.
        """
        parent_map = {}
        
        # First pass: build map with basic info
        for chunk in chunks:
            parent_text = chunk.get("metadata", {}).get("parent_text")
            if not parent_text:
                parent_text = chunk["text"]
            
            if parent_text not in parent_map:
                parent_map[parent_text] = {
                    "text": parent_text,
                    "metadata": {
                        "source": set(),
                        "page": set(),
                        "chunk_type": "parent",
                        "num_children": 0
                    },
                    "score": chunk.get("score", 0.0),
                    "rerank_score": chunk.get("rerank_score", 0.0)
                }
            
            # Update sources and pages incrementally
            parent_map[parent_text]["metadata"]["source"].add(
                chunk.get("metadata", {}).get("source", "unknown")
            )
            parent_map[parent_text]["metadata"]["page"].add(
                chunk.get("metadata", {}).get("page", 0)
            )
            parent_map[parent_text]["metadata"]["num_children"] += 1
            
            # Keep best score (higher is better)
            current_score = chunk.get("rerank_score", chunk.get("score", 0.0))
            if current_score > parent_map[parent_text].get("rerank_score", 0.0):
                parent_map[parent_text]["rerank_score"] = current_score
        
        # Convert sets to lists for JSON serialization
        result = []
        for parent_text, data in parent_map.items():
            data["metadata"]["source"] = list(data["metadata"]["source"])
            data["metadata"]["page"] = list(data["metadata"]["page"])
            result.append(data)
        
        return result

    def retrieve(self, query: str) -> List[Dict]:
        """
        Full retrieval pipeline: embed → search → (optional rerank) → deduplicate parents.
        
        Returns:
            List of documents (parent text + metadata) sorted by relevance.
        """
        # 1. Embed query
        logger.debug(f"Embedding query: {query[:100]}...")
        query_embedding = self.embedder.embed([query])[0]
        
        # 2. Initial vector search (child chunks)
        try:
            child_chunks = self.vector_store.search_with_embedding(query_embedding, self.top_k_initial)
            logger.debug(f"Retrieved {len(child_chunks)} child chunks")
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []
        
        if not child_chunks:
            logger.warning("No chunks retrieved.")
            return []
        
        # 3. Optional reranking
        if self.use_reranker and self.reranker:
            try:
                reranked = self.reranker.rerank(query, child_chunks, self.top_k_final)
                logger.debug(f"Reranked to {len(reranked)} chunks")
            except Exception as e:
                logger.error(f"Reranking failed, falling back to initial ordering: {e}")
                reranked = child_chunks[:self.top_k_final]
        else:
            reranked = child_chunks[:self.top_k_final]
        
        # 4. Convert child chunks to parent-level documents
        parent_docs = self._extract_parent_documents(reranked)
        
        # 5. Sort by rerank score (if available) or original score
        if self.use_reranker and any(d.get("rerank_score") for d in parent_docs):
            parent_docs.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        else:
            parent_docs.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        
        logger.info(f"Returning {len(parent_docs)} unique parent documents")
        return parent_docs

    def retrieve_raw(self, query: str) -> List[Dict]:
        """
        Retrieve raw child chunks without parent extraction or reranking.
        Useful for debugging or evaluation.
        """
        query_embedding = self.embedder.embed([query])[0]
        return self.vector_store.search_with_embedding(query_embedding, self.top_k_initial)
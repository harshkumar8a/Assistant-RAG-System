from typing import List, Dict
from src.interfaces import Embedder, VectorStore, Reranker, LLMGenerator
from src.embedding.ollama_embedder import OllamaEmbedder
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.reranker import CrossEncoderReranker
from src.generation.ollama_generator import OllamaGenerator
from src.constants import TOP_K_RETRIEVAL, TOP_K_RERANK
from src.utils.file_utils import ProcessedLog
import logging
import time
import os
from langsmith import traceable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

@traceable(name="RAGPipeline fetching results",project_name = "financials-rag")
class RAGPipeline:
    def __init__(self,
                 embedder: Embedder = None,
                 vector_store: VectorStore = None,
                 reranker: Reranker = None,
                 generator: LLMGenerator = None):
        self.embedder = embedder or OllamaEmbedder()
        self.vector_store = vector_store or ChromaVectorStore()
        self.reranker = reranker or CrossEncoderReranker()
        self.generator = generator or OllamaGenerator()
        logger.info(
            f"RAG Pipeline initialized | "
            f"retrieval_k={TOP_K_RETRIEVAL} | "
            f"rerank_k={TOP_K_RERANK}"
        )

    def answer(self, query: str) -> Dict:
        total_start = time.time()
        try:
            logger.info(
                f"Processing query: "
                f"{query[:150]}"
            )
            # 1. Embed query
            embed_start = time.time()
            query_embedding = self.embedder.embed([query])[0]
            logger.info(
                f"Query embedding completed "
                f"({time.time() - embed_start:.2f}s)"
            )
            # 2. Retrieve top-K from vector store
            retrieval_start = time.time()

            retrieved = self.vector_store.search_with_embedding(query_embedding, TOP_K_RETRIEVAL)
            logger.info(
                f"Retrieved {len(retrieved)} chunks "
                f"({time.time() - retrieval_start:.2f}s)"
            )
            if not retrieved:

                logger.warning(
                    "No documents retrieved."
                )

                return {
                    "answer": "No relevant documents found.",
                    "sources": [],
                    "contradictions": [],
                    "insufficient_context": True
                }
            # 3. Rerank to top-M
            rerank_start = time.time()

            reranked = self.reranker.rerank(query, retrieved, TOP_K_RERANK)
            logger.info(
                f"Reranked {len(retrieved)} -> "
                f"{len(reranked)} chunks "
                f"({time.time() - rerank_start:.2f}s)"
            )
            # 4. Build context from reranked chunks (use parent text if child, but we have text)
            context = "\n\n---\n\n".join([doc["text"] for doc in reranked])
            logger.info(
                f"Context built | "
                f"chars={len(context):,}"
            )
            sources = [{"file": doc["metadata"].get("source", "unknown"),
                        "page": doc["metadata"].get("page", 0),
                        "chunk_text": doc["text"][:200]} for doc in reranked]
            logger.debug(
                f"Prepared {len(sources)} sources"
            )
            # 5. Generate answer
            generation_start = time.time()
            answer_json = self.generator.generate(query, context)
            logger.info(
                f"Generation completed "
                f"({time.time() - generation_start:.2f}s)"
            )
            # Add sources to output
            answer_json["sources"] = sources
            logger.info(
                f"Pipeline completed "
                f"in {time.time() - total_start:.2f}s"
            )
            return answer_json
        except Exception as e:

            logger.exception(
                f"Pipeline failed: {e}"
            )

            return {
                "answer": "An internal error occurred.",
                "sources": [],
                "contradictions": [],
                "insufficient_context": True,
                "error": str(e)
            }
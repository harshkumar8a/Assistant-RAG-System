from sentence_transformers import CrossEncoder
from typing import List, Dict
from src.interfaces import Reranker
import os
from langsmith import traceable


@traceable(name="Reranking the query",project_name = "financials-rag")
class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, documents: List[Dict], top_k: int) -> List[Dict]:
        pairs = [(query, doc["text"]) for doc in documents]
        scores = self.model.predict(pairs)
        for doc, score in zip(documents, scores):
            doc["rerank_score"] = float(score)
        sorted_docs = sorted(documents, key=lambda x: x["rerank_score"], reverse=True)
        return sorted_docs[:top_k]
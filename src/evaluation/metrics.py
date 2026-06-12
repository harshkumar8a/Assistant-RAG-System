# src/evaluation/metrics.py
from typing import List, Dict

def hit_rate(retrieved_docs: List[Dict], ground_truth_doc_ids: List[str]) -> float:
    """Fraction of relevant documents retrieved in top-K."""
    if not ground_truth_doc_ids:
        return 0.0
    retrieved_ids = [doc["metadata"].get("source", "") for doc in retrieved_docs]
    hits = sum(1 for gt in ground_truth_doc_ids if gt in retrieved_ids)
    return hits / len(ground_truth_doc_ids)

def mrr(retrieved_docs: List[Dict], ground_truth_doc_ids: List[str]) -> float:
    """Mean Reciprocal Rank: 1/rank of first relevant doc."""
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc["metadata"].get("source", "") in ground_truth_doc_ids:
            return 1.0 / rank
    return 0.0

def faithfulness(generated_answer: str, context: str, llm_generator) -> float:
    """
    Use an LLM to judge if the answer is faithful to the context.
    Returns a float between 0.0 and 1.0.
    """
    prompt = f"""You are an evaluation judge. Rate the faithfulness of the answer to the provided context on a scale from 0.0 to 1.0, where 1.0 means the answer is completely supported by the context and contains no hallucination.

Context:
{context}

Answer:
{generated_answer}

Faithfulness score (float, 0.0 to 1.0, only output the number):"""
    
    # Use a low temperature and expect a float
    response = llm_generator.generate(prompt, context="")  # reuse generate but careful: it expects query/context
    # Simpler: call Ollama directly for judge (to avoid recursion)
    import requests
    from src.config import settings
    resp = requests.post(
        f"{settings.ollama_base_url}/api/generate",
        json={"model": settings.llm_model, "prompt": prompt, "stream": False, "options": {"temperature": 0.0}}
    )
    score_str = resp.json().get("response", "0.0").strip()
    try:
        return float(score_str)
    except ValueError:
        return 0.0
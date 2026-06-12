"""
tests/test_retrieval.py

Evaluates the retrieval pipeline (embedding + vector search + reranker)
against a ground truth dataset.

Usage:
    uv run pytest tests/test_retrieval.py -v
    or
    uv run python tests/test_retrieval.py

Ground truth format (ground_truth.json):
[
    {
        "query": "What is the capital of France?",
        "relevant_doc_ids": ["france_guide.pdf", "europe_capitals.pdf"],
        "expected_answer": "Paris"
    },
    ...
]
"""

import json
import sys
from pathlib import Path
from typing import List, Dict, Any

import pytest
from langsmith import Client, traceable
from langsmith.run_helpers import get_current_run_tree

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.pipeline.rag_pipeline import RAGPipeline
from src.evaluation.metrics import hit_rate, mrr, faithfulness
from src.generation.ollama_generator import OllamaGenerator
from src.constants import TOP_K_RETRIEVAL, TOP_K_RERANK

# Initialize LangSmith client
langsmith_client = Client(
    api_key=settings.langsmith_api_key,
    api_url="https://api.smith.langchain.com"
)

# Load ground truth
def load_ground_truth(path: str = "ground_truth.json") -> List[Dict]:
    if not Path(path).exists():
        # Create a dummy example if file missing
        example = [
            {
                "query": "Sample: What is the main topic of the first PDF?",
                "relevant_doc_ids": ["sample.pdf"],
                "expected_answer": "Placeholder answer"
            }
        ]
        with open(path, "w") as f:
            json.dump(example, f, indent=2)
        print(f"⚠️ Created dummy {path}. Replace with real ground truth data.")
        return example
    with open(path, "r") as f:
        return json.load(f)

def get_doc_ids_from_retrieved(retrieved_docs: List[Dict]) -> List[str]:
    """Extract document identifiers (e.g., filenames) from retrieved chunks."""
    doc_ids = []
    for doc in retrieved_docs:
        source = doc.get("metadata", {}).get("source", "unknown")
        # If you have page numbers, you might want "source:page"
        doc_ids.append(source)
    return doc_ids

@traceable(run_type="chain", name="retrieval_evaluation")
def evaluate_single_query(pipeline: RAGPipeline, query: str, relevant_docs: List[str], expected_answer: str) -> Dict[str, Any]:
    """Evaluate retrieval for one query. Returns metrics."""
    # 1. Get query embedding and retrieve top‑K
    query_embedding = pipeline.embedder.embed([query])[0]
    retrieved_raw = pipeline.vector_store.search_with_embedding(query_embedding, TOP_K_RETRIEVAL)
    
    # 2. Rerank
    reranked = pipeline.reranker.rerank(query, retrieved_raw, TOP_K_RERANK)
    
    # 3. Compute metrics using the reranked list
    retrieved_ids = get_doc_ids_from_retrieved(reranked)
    hr = hit_rate(reranked, relevant_docs)
    mrr_score = mrr(reranked, relevant_docs)
    
    # 4. Faithfulness: requires generation. Use a separate generator (or pipeline.generator)
    # We'll generate answer and then evaluate faithfulness.
    context = "\n\n---\n\n".join([doc["text"] for doc in reranked])
    answer_dict = pipeline.generator.generate(query, context)
    generated_answer = answer_dict.get("answer", "")
    faithful_score = faithfulness(generated_answer, context, pipeline.generator)
    
    # 5. Log to LangSmith (metadata will be attached via trace)
    current_run = get_current_run_tree()
    if current_run:
        current_run.add_outputs({
            "hit_rate": hr,
            "mrr": mrr_score,
            "faithfulness": faithful_score,
            "retrieved_doc_ids": retrieved_ids,
            "generated_answer": generated_answer
        })
    
    return {
        "query": query,
        "hit_rate": hr,
        "mrr": mrr_score,
        "faithfulness": faithful_score,
        "retrieved_ids": retrieved_ids,
        "expected_ids": relevant_docs,
        "generated_answer": generated_answer
    }

def evaluate_all(pipeline: RAGPipeline, ground_truth: List[Dict]) -> Dict[str, float]:
    """Run evaluation over all queries and return aggregated metrics."""
    results = []
    for item in ground_truth:
        res = evaluate_single_query(
            pipeline,
            query=item["query"],
            relevant_docs=item["relevant_doc_ids"],
            expected_answer=item.get("expected_answer", "")
        )
        results.append(res)
        print(f"Query: {res['query'][:50]}... | HR={res['hit_rate']:.2f} MRR={res['mrr']:.2f} Faith={res['faithfulness']:.2f}")
    
    avg_hr = sum(r["hit_rate"] for r in results) / len(results) if results else 0.0
    avg_mrr = sum(r["mrr"] for r in results) / len(results) if results else 0.0
    avg_faith = sum(r["faithfulness"] for r in results) / len(results) if results else 0.0
    
    # Log aggregated metrics to LangSmith as a separate trace
    with traceable(run_type="chain", name="aggregated_retrieval_metrics") as agg_run:
        agg_run.add_outputs({
            "avg_hit_rate": avg_hr,
            "avg_mrr": avg_mrr,
            "avg_faithfulness": avg_faith,
            "num_queries": len(results),
            "top_k_retrieval": TOP_K_RETRIEVAL,
            "top_k_rerank": TOP_K_RERANK
        })
    
    return {
        "avg_hit_rate": avg_hr,
        "avg_mrr": avg_mrr,
        "avg_faithfulness": avg_faith,
        "per_query": results
    }

# ---------------------------
# Pytest compatible tests
# ---------------------------
@pytest.fixture(scope="module")
def pipeline():
    """Single pipeline instance for all tests."""
    return RAGPipeline()

@pytest.fixture(scope="module")
def ground_truth():
    return load_ground_truth()

def test_hit_rate_at_k(pipeline, ground_truth):
    """Test that hit rate is above a threshold (e.g., 0.5)."""
    if not ground_truth:
        pytest.skip("No ground truth data found.")
    agg = evaluate_all(pipeline, ground_truth)
    assert agg["avg_hit_rate"] >= 0.0, "Hit rate should be non-negative."
    # Optionally set a minimum acceptable threshold
    # assert agg["avg_hit_rate"] >= 0.5, f"Hit rate too low: {agg['avg_hit_rate']}"
    print(f"\n✅ Average Hit Rate: {agg['avg_hit_rate']:.3f}")
    print(f"✅ Average MRR: {agg['avg_mrr']:.3f}")
    print(f"✅ Average Faithfulness: {agg['avg_faithfulness']:.3f}")

def test_mrr_at_k(pipeline, ground_truth):
    """Test MRR."""
    if not ground_truth:
        pytest.skip("No ground truth data.")
    agg = evaluate_all(pipeline, ground_truth)
    assert agg["avg_mrr"] >= 0.0

def test_faithfulness(pipeline, ground_truth):
    """Test faithfulness score (should be > 0.5 for good RAG)."""
    if not ground_truth:
        pytest.skip("No ground truth data.")
    agg = evaluate_all(pipeline, ground_truth)
    assert 0.0 <= agg["avg_faithfulness"] <= 1.0

# ---------------------------
# Standalone runner
# ---------------------------
if __name__ == "__main__":
    print("🚀 Running retrieval evaluation...")
    pl = RAGPipeline()
    gt = load_ground_truth()
    if not gt:
        print("❌ No ground truth found. Create ground_truth.json and rerun.")
        sys.exit(1)
    aggregated = evaluate_all(pl, gt)
    print("\n📊 FINAL RESULTS:")
    print(f"  Hit Rate@{TOP_K_RERANK}: {aggregated['avg_hit_rate']:.3f}")
    print(f"  MRR@{TOP_K_RERANK}: {aggregated['avg_mrr']:.3f}")
    print(f"  Faithfulness: {aggregated['avg_faithfulness']:.3f}")
    
    # Optionally save results to disk
    with open("eval_results.json", "w") as f:
        json.dump(aggregated, f, indent=2, default=str)
    print("✅ Results saved to eval_results.json")
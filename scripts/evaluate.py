import json
import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Dict, Any
from collections import defaultdict

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline.rag_pipeline import RAGPipeline
from src.constants import TOP_K_RETRIEVAL, TOP_K_RERANK
from src.embedding.ollama_embedder import OllamaEmbedder
from src.vector_store.chroma_store import ChromaVectorStore
from src.retrieval.reranker import CrossEncoderReranker

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# Retrieval Metrics
def hit_rate(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """Fraction of relevant documents found in retrieved set."""
    if not relevant_ids:
        return 0.0
    hits = sum(1 for rid in retrieved_ids if rid in relevant_ids)
    return hits / len(relevant_ids)


def mrr(retrieved_ids: List[str], relevant_ids: List[str]) -> float:
    """Mean Reciprocal Rank: 1 / rank of first relevant document."""
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """Precision@K (k = len(retrieved_ids) is standard)."""
    if not retrieved_ids or k <= 0:
        return 0.0
    k = min(k, len(retrieved_ids))
    relevant_in_top_k = sum(1 for rid in retrieved_ids[:k] if rid in relevant_ids)
    return relevant_in_top_k / k


# Generation Metrics (using LLM-as-judge)
def faithfulness_llm(generated_answer: str, context: str, llm_generator) -> float:
    """
    Ask an LLM to rate faithfulness (0.0 to 1.0).
    Reuses your OllamaGenerator.
    """
    prompt = f"""You are an evaluation judge. Rate the faithfulness of the answer to the provided context on a scale from 0.0 to 1.0, where 1.0 means the answer is completely supported by the context and contains no hallucination.

Context:
{context}

Answer:
{generated_answer}

Faithfulness score (float, 0.0 to 1.0, only output the number):"""
    
    # Use a lightweight call: we can reuse the generator but with a dummy context
    # To avoid recursion, we directly call Ollama with a simple prompt.
    try:
        response = llm_generator.generate(prompt, "")  # our generate expects query, context; we adapt
        # The generate method returns a dict with "answer" field
        score_str = response.get("answer", "0.0").strip()
        return float(score_str)
    except Exception as e:
        logger.warning(f"Faithfulness scoring failed: {e}")
        return 0.0


def answer_correctness_llm(generated_answer: str, expected_answer: str, llm_generator) -> float:
    """
    Ask LLM to rate semantic similarity/correctness between generated and expected answer.
    """
    prompt = f"""You are an evaluation judge. Rate the correctness of the generated answer compared to the expected answer on a scale from 0.0 to 1.0, where 1.0 means they are semantically identical or the generated answer contains all key facts.

Expected answer:
{expected_answer}

Generated answer:
{generated_answer}

Correctness score (float, 0.0 to 1.0, only output the number):"""
    
    try:
        response = llm_generator.generate(prompt, "")
        score_str = response.get("answer", "0.0").strip()
        return float(score_str)
    except Exception as e:
        logger.warning(f"Correctness scoring failed: {e}")
        return 0.0


# Main Evaluation Orchestrator
class RAGEvaluator:
    def __init__(self, pipeline: RAGPipeline, golden_path: str):
        self.pipeline = pipeline
        self.golden = self._load_golden(golden_path)
        self.results = []
        self.llm_judge = pipeline.generator  # reuse for faithfulness/correctness

    def _load_golden(self, path: str) -> List[Dict]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data)} golden samples")
        return data

    def _extract_retrieved_doc_ids(self, retrieved_chunks: List[Dict]) -> List[str]:
        """Extract source filenames from retrieved chunks (for hit rate / MRR)."""
        doc_ids = []
        for chunk in retrieved_chunks:
            source = chunk.get("metadata", {}).get("source", "unknown")
            doc_ids.append(source)
        return doc_ids

    def evaluate_retrieval_only(self, sample: Dict) -> Dict:
        """Run only retrieval (embedding + search + rerank) and compute metrics."""
        query = sample["query"]
        relevant_ids = sample["relevant_doc_ids"]
        
        # Retrieve using pipeline components directly
        query_embedding = self.pipeline.embedder.embed([query])[0]
        raw_chunks = self.pipeline.vector_store.search_with_embedding(query_embedding, TOP_K_RETRIEVAL)
        reranked = self.pipeline.reranker.rerank(query, raw_chunks, TOP_K_RERANK)
        retrieved_ids = self._extract_retrieved_doc_ids(reranked)
        
        return {
            "query": query,
            "retrieved_ids": retrieved_ids,
            "hit_rate": hit_rate(retrieved_ids, relevant_ids),
            "mrr": mrr(retrieved_ids, relevant_ids),
            "precision": precision_at_k(retrieved_ids, relevant_ids, TOP_K_RERANK)
        }

    def evaluate_generation_only(self, sample: Dict) -> Dict:
        """Run full pipeline and then evaluate faithfulness & correctness."""
        query = sample["query"]
        expected = sample.get("expected_answer", "")
        
        full_result = self.pipeline.answer(query)
        generated = full_result.get("answer", "")
        context = "\n".join([s.get("chunk_text", "") for s in full_result.get("sources", [])])
        
        faithfulness = faithfulness_llm(generated, context, self.llm_judge)
        correctness = answer_correctness_llm(generated, expected, self.llm_judge) if expected else 0.0
        
        return {
            "query": query,
            "generated_answer": generated,
            "faithfulness": faithfulness,
            "answer_correctness": correctness,
            "insufficient_context": full_result.get("insufficient_context", False)
        }

    def evaluate_end_to_end(self, sample: Dict) -> Dict:
        """Full evaluation: retrieval + generation + timing."""
        start = time.time()
        ret_metrics = self.evaluate_retrieval_only(sample)
        gen_metrics = self.evaluate_generation_only(sample)
        elapsed = time.time() - start
        
        return {
            **ret_metrics,
            **gen_metrics,
            "latency_seconds": elapsed
        }

    def run(self, mode: str = "end_to_end") -> Dict[str, Any]:
        """
        mode: 'retrieval', 'generation', or 'end_to_end'
        """
        results = []
        for i, sample in enumerate(self.golden):
            logger.info(f"Evaluating sample {i+1}/{len(self.golden)}: {sample['query'][:50]}...")
            try:
                if mode == "retrieval":
                    res = self.evaluate_retrieval_only(sample)
                elif mode == "generation":
                    res = self.evaluate_generation_only(sample)
                else:
                    res = self.evaluate_end_to_end(sample)
                results.append(res)
            except Exception as e:
                logger.error(f"Failed on sample {i}: {e}")
                results.append({"error": str(e), "query": sample.get("query", "")})
        
        # Aggregate metrics
        agg = self._aggregate(results, mode)
        return {"mode": mode, "samples": results, "aggregated": agg}

    def _aggregate(self, results: List[Dict], mode: str) -> Dict:
        """Compute averages for key metrics."""
        agg = {}
        metrics_keys = []
        if mode in ["retrieval", "end_to_end"]:
            metrics_keys += ["hit_rate", "mrr", "precision"]
        if mode in ["generation", "end_to_end"]:
            metrics_keys += ["faithfulness", "answer_correctness"]
        if mode == "end_to_end":
            metrics_keys.append("latency_seconds")
        
        for key in metrics_keys:
            values = [r[key] for r in results if key in r and isinstance(r[key], (int, float))]
            if values:
                agg[f"avg_{key}"] = sum(values) / len(values)
                agg[f"min_{key}"] = min(values)
                agg[f"max_{key}"] = max(values)
        agg["total_samples"] = len(results)
        return agg


# CLI Entry Point
def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline with golden dataset")
    parser.add_argument("--golden", required=True, help="Path to golden dataset JSON file")
    parser.add_argument("--mode", choices=["retrieval", "generation", "end_to_end"], default="end_to_end",
                        help="Evaluation mode")
    parser.add_argument("--output", default="evaluation_report.json", help="Output JSON file")
    args = parser.parse_args()

    # Initialize pipeline (all components)
    logger.info("Initializing RAG pipeline...")
    pipeline = RAGPipeline()  # uses your existing constructor defaults

    evaluator = RAGEvaluator(pipeline, args.golden)
    logger.info(f"Running {args.mode} evaluation...")
    report = evaluator.run(mode=args.mode)

    # Save report
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    logger.info(f"Report saved to {args.output}")

    # Print summary
    print("\n" + "="*60)
    print(f"EVALUATION SUMMARY ({args.mode.upper()})")
    print("="*60)
    agg = report["aggregated"]
    for k, v in agg.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    print("="*60)


if __name__ == "__main__":
    main()
import json
from src.pipeline.rag_pipeline import RAGPipeline
from src.evaluation.metrics import hit_rate, mrr

def test_ground_truth():
    with open("ground_truth.json") as f:
        qa_pairs = json.load(f)  # format: [{"query": "...", "relevant_docs": ["doc1.pdf"]}]
    pipeline = RAGPipeline()
    hits = []
    mrrs = []
    for item in qa_pairs:
        query = item["query"]
        # retrieve without generation
        emb = pipeline.embedder.embed([query])[0]
        retrieved = pipeline.vector_store.search_with_embedding(emb, TOP_K_RETRIEVAL)
        hr = hit_rate(retrieved, item["relevant_docs"])
        mrr_val = mrr(retrieved, item["relevant_docs"])
        hits.append(hr)
        mrrs.append(mrr_val)
    print(f"Avg Hit Rate: {sum(hits)/len(hits):.2f}")
    print(f"Avg MRR: {sum(mrrs)/len(mrrs):.2f}")
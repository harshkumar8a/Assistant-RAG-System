import sys
import json
import time
import logging
from src.pipeline.rag_pipeline import RAGPipeline
import os
from langsmith import traceable

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@traceable(name="query",project_name = "financials-rag")
def main():
    # If a query is provided as a command-line argument, use it
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        # Fall back to interactive mode
        query = input("What is your Question: ")
        if query.lower() == "exit":
            return

    logger.info(f"Query: {query}")
    pipeline = RAGPipeline()
    start = time.time()
    result = pipeline.answer(query)
    logger.info(f"Completed in {time.time() - start:.2f}s")
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
import requests
import time
from typing import List
from src.config import settings
from src.interfaces import Embedder
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

class OllamaEmbedder(Embedder):
    def __init__(self, retries: int = 4):
        self.url = f"{settings.ollama_base_url}/api/embeddings"
        self.model = settings.embedding_model
        self.retries = retries

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(requests.exceptions.ConnectionError)
    )
    def _embed_single(self, text: str) -> List[float]:
        response = requests.post(self.url, json={"model": self.model, "prompt": text}, timeout=30)
        response.raise_for_status()
        return response.json()["embedding"]

    def embed(self, texts: List[str]) -> List[List[float]]:
        embeddings = []
        for i, text in enumerate(texts):
            try:
                emb = self._embed_single(text)
                embeddings.append(emb)
                if (i + 1) % 50 == 0:
                    print(f"  Embedded {i+1}/{len(texts)} chunks")
            except Exception as e:
                print(f"Failed to embed chunk {i}: {e}")
                raise
        return embeddings
from abc import ABC, abstractmethod
from typing import List, Dict, Any

class DocumentLoader(ABC):
    @abstractmethod
    def load(self, file_path: str) -> str:
        pass

class TextCleaner(ABC):
    @abstractmethod
    def clean(self, text: str) -> str:
        pass

class Chunker(ABC):
    @abstractmethod
    def chunk(self, text: str, metadata: Dict) -> List[Dict]:
        """Returns list of dicts: {'text': str, 'metadata': {...}, 'type': 'parent'|'child'}"""
        pass

class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        pass

class VectorStore(ABC):
    @abstractmethod
    def add_documents(self, chunks: List[Dict], embeddings: List[List[float]]):
        pass
    @abstractmethod
    def similarity_search(self, query: str, k: int) -> List[Dict]:
        pass

class Reranker(ABC):
    @abstractmethod
    def rerank(self, query: str, documents: List[Dict], top_k: int) -> List[Dict]:
        pass

class LLMGenerator(ABC):
    @abstractmethod
    def generate(self, query: str, context: str) -> Dict:
        """Returns JSON dict with answer, sources, contradictions, insufficient_context flag"""
        pass
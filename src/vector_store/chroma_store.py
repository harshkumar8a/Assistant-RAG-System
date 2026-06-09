import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict
from src.config import settings
from src.interfaces import VectorStore

class ChromaVectorStore(VectorStore):
    def __init__(self, collection_name: str = "rag_docs"):
        self.client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, chunks: List[Dict], embeddings: List[List[float]]):
        ids = [f"{chunk['metadata']['source']}_{i}" for i, chunk in enumerate(chunks)]
        metadatas = [chunk["metadata"] for chunk in chunks]
        texts = [chunk["text"] for chunk in chunks]
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
    )

    def similarity_search(self, query: str, k: int) -> List[Dict]:
        # Get query embedding (call embedder outside, but for simplicity we'll assume embedder injected)
        # Actually we need embedder in retriever, not here. Keep this as raw search.
        # But to implement interface, we'll accept query string and embed inside? No – better to pass embedding.
        # Let's modify: method will accept query_embedding.
        pass

    def search_with_embedding(self, query_embedding: List[float], k: int) -> List[Dict]:
        results = self.collection.query(query_embeddings=[query_embedding], n_results=k)
        documents = []
        for i in range(len(results['ids'][0])):
            documents.append({
                "text": results['documents'][0][i],
                "metadata": results['metadatas'][0][i],
                "score": 1 - results['distances'][0][i]  # cosine distance to similarity
            })
        return documents
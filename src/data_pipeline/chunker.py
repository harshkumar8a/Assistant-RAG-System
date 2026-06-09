import nltk
from typing import List, Dict
from src.constants import PARENT_CHUNK_SIZE, CHILD_CHUNK_SIZE, CHUNK_OVERLAP
from src.interfaces import Chunker

nltk.download('punkt_tab')

class ParentChildChunker(Chunker):
    def __init__(self):
        self.parent_size = PARENT_CHUNK_SIZE
        self.child_size = CHILD_CHUNK_SIZE
        self.overlap_tokens = int(CHILD_CHUNK_SIZE * CHUNK_OVERLAP)

    def _tokenize(self, text: str) -> List[str]:
        return nltk.word_tokenize(text)

    def _detokenize(self, tokens: List[str]) -> str:
        return " ".join(tokens)

    def chunk(self, text: str, metadata: Dict) -> List[Dict]:
        tokens = self._tokenize(text)
        # Parent chunks (non-overlapping)
        parent_chunks = []
        for i in range(0, len(tokens), self.parent_size):
            parent_tokens = tokens[i:i+self.parent_size]
            parent_chunks.append(self._detokenize(parent_tokens))
        
        # Child chunks with overlap (sliding window)
        child_chunks = []
        stride = self.child_size - self.overlap_tokens
        for i in range(0, len(tokens), stride):
            child_tokens = tokens[i:i+self.child_size]
            if len(child_tokens) < self.child_size // 2:
                continue  # skip tiny fragments
            child_chunks.append(self._detokenize(child_tokens))
        
        all_chunks = []
        # Store parent chunks with metadata
        for idx, parent_text in enumerate(parent_chunks):
            all_chunks.append({
                "text": parent_text,
                "metadata": {**metadata, "chunk_type": "parent", "parent_idx": idx},
                "type": "parent"
            })
        # Store child chunks linked to parent (by index range)
        for idx, child_text in enumerate(child_chunks):
            all_chunks.append({
                "text": child_text,
                "metadata": {**metadata, "chunk_type": "child", "child_idx": idx},
                "type": "child"
            })
        return all_chunks
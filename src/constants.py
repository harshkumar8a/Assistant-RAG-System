# Chunking
PARENT_CHUNK_SIZE = 800   # tokens
CHILD_CHUNK_SIZE = 200    # tokens
CHUNK_OVERLAP = 0.2       # 20% of child size = 40 tokens

# Retrieval
TOP_K_RETRIEVAL = 4
TOP_K_RERANK = 2

# Embedding
EMBEDDING_DIM = 768  # nomic-embed-text

# Generation
TEMPERATURE = 0.2
STREAM = True
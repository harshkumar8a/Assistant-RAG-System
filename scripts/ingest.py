#!/usr/bin/env python3
"""
scripts/ingest.py

Ingest PDFs into ChromaDB with:
- PDF loading
- Text cleaning
- Parent-child chunking
- Ollama embeddings
- ChromaDB persistence
- File deduplication
- tqdm progress bars
"""

import sys
import time
import logging
from pathlib import Path
from langsmith import traceable
from tqdm.auto import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import settings
from src.utils.file_utils import ProcessedLog
from src.data_pipeline.pdf_loader import PDFLoader
from src.data_pipeline.cleaner import PDFTextCleaner
from src.data_pipeline.chunker import ParentChildChunker
from src.embedding.ollama_embedder import OllamaEmbedder
from src.vector_store.chroma_store import ChromaVectorStore


# Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# Main Ingestion
@traceable(name="ingest_all_pdfs",project_name = "financials-rag")
def ingest_all_pdfs(pdf_folder: str):
    """Ingest all PDFs from folder into ChromaDB."""

    pdf_folder_path = Path(pdf_folder)

    if not pdf_folder_path.exists():
        logger.error(f"Folder not found: {pdf_folder}")
        return

    # Initialize Components

    logger.info("Initializing components...")

    log = ProcessedLog(settings.processed_log_path)

    loader = PDFLoader()

    cleaner = PDFTextCleaner(
        remove_headers_footers=True,
        fix_hyphenation=True,
        normalize_whitespace=True
    )

    chunker = ParentChildChunker()

    embedder = OllamaEmbedder()

    vector_store = ChromaVectorStore()

    pdf_files = list(pdf_folder_path.glob("*.pdf"))

    if not pdf_files:
        logger.warning("No PDF files found.")
        return

    logger.info(f"Found {len(pdf_files)} PDF(s)")

    # Process PDFs

    for pdf_path in tqdm(
        pdf_files,
        desc="Processing PDFs",
        unit="pdf",
        colour="green"
    ):

        if log.is_processed(str(pdf_path)):
            logger.info(f"Skipping {pdf_path.name} (already processed)")
            continue

        logger.info(f"Starting ingestion: {pdf_path.name}")

        start_time = time.time()

        try:

            # 1. Load PDF

            raw_text = loader.load(str(pdf_path))

            if not raw_text or len(raw_text.strip()) < 100:
                logger.warning(
                    f"{pdf_path.name} contains too little text."
                )
                continue

            # 2. Clean Text

            cleaned_text = cleaner.clean(raw_text)

            # 3. Chunk Text
            all_chunks = chunker.chunk(
                cleaned_text,
                {
                    "source": pdf_path.name,
                    "page": 0
                }
            )

            parent_chunks = [
                chunk for chunk in all_chunks
                if chunk["type"] == "parent"
            ]

            child_chunks = [
                chunk for chunk in all_chunks
                if chunk["type"] == "child"
            ]

            if not child_chunks:
                logger.warning(
                    f"No child chunks generated for {pdf_path.name}"
                )
                continue

            logger.info(
                f"Generated "
                f"{len(parent_chunks)} parent chunks and "
                f"{len(child_chunks)} child chunks"
            )

            # 4. Parent ↔ Child Mapping

            for child in tqdm(
                child_chunks,
                desc="Linking Parents",
                unit="chunk",
                leave=False,
                colour="cyan"
            ):

                child_text = child["text"]

                parent_text = None

                for parent in parent_chunks:

                    if child_text in parent["text"]:
                        parent_text = parent["text"]
                        break

                if parent_text is None:
                    parent_text = child_text

                child["metadata"]["parent_text"] = parent_text

            # 5. Generate Embeddings

            texts_to_embed = [
                chunk["text"]
                for chunk in child_chunks
            ]

            logger.info(
                f"Generating embeddings for "
                f"{len(texts_to_embed)} chunks..."
            )

            embedding_start = time.time()

            with tqdm(
                total=len(texts_to_embed),
                desc="Embedding",
                unit="chunk",
                leave=False,
                colour="blue"
            ) as pbar:

                embeddings = embedder.embed(texts_to_embed)

                pbar.update(len(texts_to_embed))

            logger.info(
                f"Embeddings generated in "
                f"{time.time() - embedding_start:.2f}s"
            )

            # 6. Save to ChromaDB

            logger.info("Saving vectors to ChromaDB...")

            batch_size = 100

            for i in tqdm(
                range(0, len(child_chunks), batch_size),
                desc="Saving",
                unit="batch",
                leave=False,
                colour="yellow"
            ):

                batch_chunks = child_chunks[i:i + batch_size]

                batch_embeddings = embeddings[i:i + batch_size]

                vector_store.add_documents(
                    batch_chunks,
                    batch_embeddings
                )

            # 7. Update Processed Log

            log.mark_processed(
                str(pdf_path),
                {
                    "num_chunks": len(child_chunks),
                    "num_parents": len(parent_chunks),
                    "processed_at": time.strftime(
                        "%Y-%m-%d %H:%M:%S"
                    )
                }
            )

            elapsed = time.time() - start_time

            logger.info(
                f"Completed {pdf_path.name} "
                f"({len(child_chunks)} chunks) "
                f"in {elapsed:.2f} seconds"
            )

        except Exception as e:

            logger.exception(
                f"Failed to ingest {pdf_path.name}: {e}"
            )

    logger.info("Ingestion complete.")


# Entry Point
if __name__ == "__main__":
    ingest_all_pdfs("data/raw_pdfs")
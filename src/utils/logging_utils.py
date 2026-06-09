"""
src/utils/logging_utils.py

Centralized logging and observability setup using:
- loguru: structured, colorful console logs + file rotation
- LangSmith: trace LLM calls, retrieval steps, and evaluation metrics

Usage:
    from src.utils.logging_utils import setup_logging, get_logger, langsmith_client
    
    logger = get_logger(__name__)
    logger.info("Pipeline started")
"""

import sys
import time
from functools import wraps
from pathlib import Path
from typing import Callable, Optional, Dict, Any

from loguru import logger
from langsmith import Client as LangSmithClient
from langsmith.run_helpers import traceable

from src.config import settings


# ---------------------------
# Loguru Configuration
# ---------------------------
def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = "logs/rag_system.log",
    rotation: str = "10 MB",
    retention: str = "30 days"
):
    """
    Configure loguru logging: console + optional file rotation.
    
    Args:
        log_level: DEBUG, INFO, WARNING, ERROR, CRITICAL
        log_file: Path to log file (None = no file logging)
        rotation: Size-based rotation (e.g., "10 MB")
        retention: Time-based retention (e.g., "30 days")
    """
    # Remove default handler
    logger.remove()
    
    # Console handler with colors
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level,
        colorize=True
    )
    
    # File handler (if specified)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_path,
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {name}:{function}:{line} - {message}",
            level=log_level,
            rotation=rotation,
            retention=retention,
            compression="gz"
        )
    
    logger.info(f"Logging initialized (level={log_level}, file={log_file})")


def get_logger(name: str):
    """
    Get a loguru logger instance bound to a specific module name.
    
    Args:
        name: Usually __name__ of the calling module.
    
    Returns:
        loguru.Logger
    """
    return logger.bind(module=name)


# ---------------------------
# LangSmith Client
# ---------------------------
_langsmith_client = None

def get_langsmith_client() -> Optional[LangSmithClient]:
    """
    Initialize and return LangSmith client if API key is configured.
    Returns None if no key or if initialization fails.
    """
    global _langsmith_client
    if _langsmith_client is not None:
        return _langsmith_client
    
    try:
        if settings.langsmith_api_key and settings.langsmith_api_key != "your_key_here":
            _langsmith_client = LangSmithClient(
                api_key=settings.langsmith_api_key,
                api_url="https://api.smith.langchain.com"
            )
            logger.info(f"LangSmith client initialized for project: {settings.langsmith_project}")
            return _langsmith_client
        else:
            logger.warning("LangSmith API key not configured. Tracing disabled.")
            return None
    except Exception as e:
        logger.error(f"Failed to initialize LangSmith client: {e}")
        return None


# Helper decorator for tracing RAG steps (only if LangSmith is active)
def trace_rag_step(run_type: str = "chain", name: str = None):
    """
    Decorator to trace a function with LangSmith.
    Usage:
        @trace_rag_step(run_type="retriever", name="vector_search")
        def my_function(...):
            ...
    """
    def decorator(func: Callable):
        client = get_langsmith_client()
        if client is None:
            # No tracing, return original function
            return func
        
        # Use LangSmith's traceable decorator
        traced_func = traceable(
            run_type=run_type,
            name=name or func.__name__
        )(func)
        return traced_func
    return decorator


# ---------------------------
# Timing & Metrics Helpers
# ---------------------------
class TimingContext:
    """Context manager to measure execution time and log it."""
    def __init__(self, operation: str, logger=None):
        self.operation = operation
        self.logger = logger or get_logger("timing")
        self.start_time = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        elapsed = time.time() - self.start_time
        self.logger.info(f"{self.operation} completed in {elapsed:.3f}s")


def log_retrieval_metrics(query: str, retrieved_docs: list, reranked_docs: list, latency: float):
    """
    Log retrieval-related metrics to console and optionally LangSmith.
    """
    logger = get_logger("retrieval")
    logger.info(f"Query: {query[:100]}...")
    logger.info(f"Retrieved {len(retrieved_docs)} candidates, reranked to {len(reranked_docs)} docs in {latency:.3f}s")
    
    # Send to LangSmith as feedback if client available
    client = get_langsmith_client()
    if client:
        # This would need a run_id from a trace; simplified example
        pass


# ---------------------------
# Pipeline Logging Utilities
# ---------------------------
def log_pipeline_step(step_name: str, details: Dict[str, Any]):
    """
    Log a structured pipeline step (e.g., "embedding", "retrieval", "generation").
    """
    logger = get_logger("pipeline")
    logger.debug(f"Step '{step_name}': {details}")


# ---------------------------
# Automatic Setup on Import (optional)
# ---------------------------
# Uncomment to auto-configure logging when this module is imported
# setup_logging()
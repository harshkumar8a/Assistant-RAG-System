import os
from pydantic_settings import BaseSettings
from pydantic import Field, ConfigDict

class Settings(BaseSettings):
    # Ollama settings
    ollama_base_url: str = Field(alias="OLLAMA_BASE_URL", default="http://localhost:11434")
    embedding_model: str = Field(alias="EMBEDDING_MODEL", default="nomic-embed-text")
    llm_model: str = Field(alias="LLM_MODEL", default="llama3.2:3b")
    
    # ChromaDB settings
    chroma_persist_dir: str = Field(alias="CHROMA_PERSIST_DIR", default="data/chroma_db")
    processed_log_path: str = Field(alias="PROCESSED_LOG_PATH", default="data/processed_log.json")
    
    # LangSmith settings
    langsmith_api_key: str = Field(alias="LANGSMITH_API_KEY", default="")
    langsmith_project: str = Field(alias="LANGSMITH_PROJECT", default="personal-assistant")
    
    # Allow extra fields from .env to be ignored (so langchain_* vars don't crash)
    model_config = ConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"  
    )



settings = Settings()
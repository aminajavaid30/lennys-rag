"""Configuration module for RAG pipeline."""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Central configuration for the RAG pipeline."""

    # API Keys
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_KEY: str = os.getenv("SUPABASE_KEY", "")

    # Paths
    DATA_DIR: Path = Path(__file__).parent.parent.parent / "data"
    DATA_SAMPLE_DIR: Path = Path(__file__).parent.parent.parent / "data-sample"
    EMBEDDINGS_CACHE_DIR: Path = Path(__file__).parent.parent / "cache"

    # Embedding settings
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSION: int = 1536
    BATCH_SIZE_EMBEDDINGS: int = 50  # Reduced from 100 to 50 to prevent network errors

    # Chunking settings
    CHUNK_SIZE: int = 350  # Tokens per chunk (reduced from 512 for semantic focus)
    CHUNK_OVERLAP: int = 100  # Token overlap between chunks
    MIN_CHUNK_SIZE: int = 30  # Minimum tokens per chunk (reduced from 50)

    # Retrieval settings
    NUM_RETRIEVAL_RESULTS: int = 10  # Get more candidates for perspective diversity
    RETRIEVAL_THRESHOLD: float = 0.18  # Much lower threshold to capture moderate-similarity content

    # LLM settings
    # Note: gpt-4o-mini requires newer API access. Fallback to gpt-4-turbo or gpt-3.5-turbo if not available
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    LLM_TEMPERATURE: float = 0.2
    LLM_MAX_TOKENS: int = 900  # Allow ~200-250 word answers (4-5 sentences) with multiple perspectives
    CONTEXT_WINDOW_SIZE: int = 3000  # Tokens to include in context
    
    # Response grounding settings
    REQUIRE_CONTEXT_FOR_ANSWER: bool = True  # Only answer if context retrieved
    MIN_CONTEXT_RELEVANCE: float = 0.3  # Minimum similarity threshold for context
    
    # Semantic caching settings
    ENABLE_RESPONSE_CACHE: bool = True
    RESPONSE_CACHE_DIR: Path = Path(__file__).parent.parent / "response_cache"
    CACHE_SIMILARITY_THRESHOLD: float = 0.92  # High similarity = use cached response

    # Supabase table settings
    EMBEDDINGS_TABLE_NAME: str = "interview_embeddings"
    CONVERSATIONS_TABLE_NAME: str = "conversations"

    # Multi-turn settings
    MAX_CONVERSATION_HISTORY: int = 20
    CONVERSATION_SUMMARY_THRESHOLD: int = 10

    @classmethod
    def validate(cls) -> None:
        """Validate required configuration."""
        if not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        if not cls.SUPABASE_URL or not cls.SUPABASE_KEY:
            raise ValueError(
                "SUPABASE_URL and SUPABASE_KEY environment variables required"
            )

    @classmethod
    def get_data_dir(cls, use_sample: bool = False) -> Path:
        """Get data directory path."""
        return cls.DATA_SAMPLE_DIR if use_sample else cls.DATA_DIR

    @classmethod
    def ensure_cache_dir(cls) -> None:
        """Ensure cache directory exists."""
        cls.EMBEDDINGS_CACHE_DIR.mkdir(parents=True, exist_ok=True)


# Initialize cache directory
Config.ensure_cache_dir()

import os
from pathlib import Path


class Settings:
    OPENAI_API_KEY: str = os.environ["OPENAI_API_KEY"]

    EMBEDDING_MODEL: str = "text-embedding-3-small"
    CHAT_MODEL: str = "gpt-4o-mini"

    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    TOP_K: int = 5
    MAX_BATCH_SIZE: int = 32

    CHROMA_DIR: Path = Path(__file__).parent.parent / "chroma_db"
    UPLOAD_DIR: Path = Path(__file__).parent.parent / "uploads"
    COLLECTION_NAME: str = "documents"

    MAX_FILE_SIZE_MB: int = 20
    MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024


settings = Settings()

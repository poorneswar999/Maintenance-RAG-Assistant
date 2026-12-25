"""Local HuggingFace embeddings (no API key needed)."""
from functools import lru_cache

import config
from logger import get_logger


class EmbeddingError(Exception):
    pass


@lru_cache(maxsize=1)
def get_embeddings():
    """Load the model once; the first run downloads it from Hugging Face."""
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL,
                                     encode_kwargs={"normalize_embeddings": True})
    except Exception as exc:
        get_logger().error("Embedding initialisation failed: %s", exc)
        raise EmbeddingError(
            "The embedding model could not be loaded. Check your internet connection for the "
            "first download, and that requirements.txt installed without errors."
        ) from exc

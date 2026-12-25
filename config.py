"""Central configuration. Paths are absolute so the app works from any directory."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"
DOCUMENTS_DIR = BASE_DIR / "documents"      # bundled sample documents
UPLOADS_DIR = BASE_DIR / "uploads"          # copies of indexed files (used by rebuild)
VECTOR_DIR = BASE_DIR / "vector_db"
LOG_DIR = BASE_DIR / "logs"
RETRIEVAL_LOG = LOG_DIR / "retrieval_logs.json"
APP_LOG = LOG_DIR / "application.log"

COLLECTION_NAME = "maintenance_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
TEMPERATURE = 0

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 4
MIN_SIMILARITY = 0.20   # cosine similarity; chunks below this are ignored

ALLOWED_EXTENSIONS = {".pdf", ".txt"}
MAX_FILE_MB = 10
MAX_QUESTION_CHARS = 1000

FALLBACK = "I don't know based on the provided maintenance documents."

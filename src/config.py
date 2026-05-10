"""Central configuration for ONG RAG application."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"
USERS_FILE = BASE_DIR / "users.json"

# Load .env with override=True so project-local credentials beat any
# shell-profile exports (e.g. a corporate LiteLLM proxy in ~/.zshrc).
load_dotenv(BASE_DIR / ".env", override=True)

# All 25 potential category slugs (2 have data now)
ALL_CATEGORIES = [
    "energy",
    "fee",
    "lease",
    "location",
    "layout",
    "contract",
    "report",
    "environmental",
    "geological",
    "seismic",
    "drilling",
    "production",
    "reservoir",
    "pipeline",
    "surface",
    "subsurface",
    "regulatory",
    "financial",
    "legal",
    "health_safety",
    "engineering",
    "operations",
    "logistics",
    "hr",
    "procurement",
]

# Categories that actually have a data folder (auto-detected at runtime too)
ACTIVE_CATEGORIES = [
    d.name for d in DATA_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")
] if DATA_DIR.exists() else []

# Embedding model (free, local)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Chunking params tuned for OCR output
CHUNK_SIZE = 800          # tokens / characters
CHUNK_OVERLAP = 150
MIN_CHUNK_SIZE = 100      # discard tiny noise chunks

# Anthropic
ANTHROPIC_MODEL = "claude-sonnet-4-6"

# ChromaDB collection naming: "ong_{category}"
def collection_name(category: str) -> str:
    return f"ong_{category}"

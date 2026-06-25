import os
import logging
from pathlib import Path

# Base directory: the workspace root
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Chunking settings
DEFAULT_CHUNK_SIZE = 500  # Characters
DEFAULT_CHUNK_OVERLAP = 50  # Characters

# Supported file extensions
SUPPORTED_EXTENSIONS = {".json"}

# Logging configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# Model configurations
OLLAMA_MODEL_NAME = "qwen2.5:3b"
EMBEDDING_MODEL_NAME = "nomic-embed-text"

def setup_directories() -> None:
    """Creates the required directories for the ingestion pipeline."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Run directory setup on import
setup_directories()

# Configure global logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s"
)
logger = logging.getLogger("parasharai")
logger.info(f"Initialized configuration. BASE_DIR: {BASE_DIR}")

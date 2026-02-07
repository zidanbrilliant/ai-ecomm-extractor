import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / 'data'
RAW_DIR = DATA_DIR / 'raw'
PROCESSED_DIR = DATA_DIR / 'processed'
INTERIM_DIR = DATA_DIR / 'interim'
OUTPUT_DIR = DATA_DIR / 'output'
VECTOR_DB_DIR = BASE_DIR / 'vector_store' / 'chroma_db'

# LLM Config
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")

# Batch Processing
BATCH_SIZE = 10  # Jumlah baris per batch (sesuaikan VRAM)
MAX_WORKERS = 4  # Jumlah thread paralel (jangan terlalu banyak jika GPU terbatas)
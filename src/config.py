"""
Configuration for the translation system.
Reads from environment variables / .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# --- DeepL API ---
DEEPL_API_KEY: str = os.getenv("DEEPL_API_KEY", "")
DEEPL_API_URL: str = "https://api-free.deepl.com/v2/translate"

# --- Parallelism & batching ---
NUM_WORKERS: int = int(os.getenv("NUM_WORKERS", "16"))
BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "50"))
MAX_CHARS_PER_CALL: int = 5_000  # rough DeepL limit per request

# --- Retry / rate-limit ---
MAX_RETRIES: int = 5
INITIAL_BACKOFF_SEC: float = 1.0
BACKOFF_MULTIPLIER: float = 2.0
RATE_LIMIT_SLEEP_SEC: float = 1.5

# --- Paths ---
DATA_DIR: Path = PROJECT_ROOT / "data" / "sample"
OUTPUT_DIR: Path = PROJECT_ROOT / "output"
LOG_DIR: Path = PROJECT_ROOT / "logs"
CACHE_DIR: Path = PROJECT_ROOT / ".cache"

for d in [DATA_DIR, OUTPUT_DIR, LOG_DIR, CACHE_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- Supported languages (DeepL codes) ---
SUPPORTED_LANGUAGES = {
    "DE": "German",
    "FR": "French",
    "ES": "Spanish",
    "IT": "Italian",
    "PT-BR": "Portuguese (Brazil)",
    "JA": "Japanese",
    "ZH": "Chinese (Simplified)",
    "KO": "Korean",
    "NL": "Dutch",
    "PL": "Polish",
    "RU": "Russian",
}

SAMPLE_TARGET_LANGUAGES = ["DE", "FR", "ES", "JA", "PT-BR"]

# --- Simulated regions for dashboard analytics ---
REGIONS = {
    "NA": {"name": "North America", "languages": ["ES", "FR"]},
    "EU": {"name": "Europe", "languages": ["DE", "FR", "ES", "IT", "NL", "PL"]},
    "APAC": {"name": "Asia-Pacific", "languages": ["JA", "ZH", "KO"]},
    "LATAM": {"name": "Latin America", "languages": ["ES", "PT-BR"]},
    "MEA": {"name": "Middle East & Africa", "languages": ["FR"]},
}

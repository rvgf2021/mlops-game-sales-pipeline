"""
Utility functions for the MLOps pipeline.
"""
import os
import json
import hashlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


def ensure_dirs():
    """Create necessary directories if they don't exist."""
    for directory in [RAW_DIR, PROCESSED_DIR, MODELS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def get_data_hash(filepath: str) -> str:
    """Compute MD5 hash of a file for data versioning."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()[:8]


def save_metadata(metadata: dict, filepath: str):
    """Save metadata as JSON."""
    with open(filepath, "w") as f:
        json.dump(metadata, f, indent=2, default=str)


def load_metadata(filepath: str) -> dict:
    """Load metadata from JSON."""
    with open(filepath, "r") as f:
        return json.load(f)


def find_raw_csv() -> str:
    """Find the first CSV file in the raw data directory."""
    ensure_dirs()
    csv_files = list(RAW_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {RAW_DIR}")
    return str(csv_files[0])

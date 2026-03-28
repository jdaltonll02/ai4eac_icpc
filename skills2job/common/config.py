import os
from pathlib import Path

# Global config for reproducibility and paths
SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
SUBMISSION_DIR = DATA_DIR / 'submissions'

# Model-specific configs can be loaded from YAML/JSON if needed

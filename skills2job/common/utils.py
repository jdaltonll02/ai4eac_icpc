import sys
import os
import pickle
import logging
import pandas as pd
from pathlib import Path

def setup_logging(log_path=None):
    handler = logging.FileHandler(log_path) if log_path else logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logging.root.setLevel(logging.INFO)
    logging.root.addHandler(handler)
    # Pull HuggingFace and sentence-transformers logs into the same stream
    for lib in ('transformers', 'sentence_transformers', 'huggingface_hub'):
        logging.getLogger(lib).setLevel(logging.INFO)

def save_pickle(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def save_submission(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False)

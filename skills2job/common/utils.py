import os
import pickle
import logging
import pandas as pd
from pathlib import Path

def setup_logging(log_path=None):
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(log_path) if log_path else logging.StreamHandler()]
    )

def save_pickle(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def save_submission(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False)

import pandas as pd
import numpy as np
from typing import List
from pathlib import Path

SKILL_COLS = [f'skill_{i}' for i in range(1, 6)]
OCC_COLS = [f'occ_{i}' for i in range(1, 6)]

# Load data
def load_data(data_dir: Path, file_name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / file_name)

# Convert 5 skills to a single string (for SBERT)
def skills_to_text(row: pd.Series) -> str:
    return ' '.join([str(row[col]) for col in SKILL_COLS])

# Convert 5 skills to multi-hot encoding (for tree models)
def skills_to_multihot(row: pd.Series, all_skills: List[str]) -> np.ndarray:
    encoding = np.zeros(len(all_skills), dtype=int)
    for col in SKILL_COLS:
        if row[col] in all_skills:
            idx = all_skills.index(row[col])
            encoding[idx] = 1
    return encoding

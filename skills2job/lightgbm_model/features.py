import pandas as pd
import numpy as np
from common.preprocessing import skills_to_multihot, SKILL_COLS

class LightGBMFeatureExtractor:
    def __init__(self, all_skills):
        self.all_skills = all_skills

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return np.stack([skills_to_multihot(row, self.all_skills) for _, row in df.iterrows()])

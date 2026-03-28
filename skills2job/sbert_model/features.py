import pandas as pd
from sentence_transformers import SentenceTransformer
from common.preprocessing import skills_to_text

class SBERTFeatureExtractor:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)

    def encode_skills(self, df: pd.DataFrame) -> list:
        texts = df.apply(skills_to_text, axis=1)
        return self.model.encode(texts.tolist(), show_progress_bar=True)

    def encode_occupations(self, occ_df: pd.DataFrame, desc_col='description') -> list:
        return self.model.encode(occ_df[desc_col].astype(str).tolist(), show_progress_bar=True)

import torch
import pandas as pd
from sentence_transformers import SentenceTransformer

SKILL_COLS = [f'skill_{i}' for i in range(1, 6)]

class SBERTFeatureExtractor:
    def __init__(self, model_name='all-mpnet-base-v2', batch_size=64):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = SentenceTransformer(model_name, device=device)
        self.batch_size = batch_size

    def encode_skills(self, df: pd.DataFrame, skill_lookup: dict) -> list:
        """Encode each row's 5 skills as a pseudo job description."""
        texts = []
        for _, row in df.iterrows():
            skill_names = [skill_lookup.get(row[c], str(row[c])).split(' | ')[0] for c in SKILL_COLS]
            skill_descs = [skill_lookup.get(row[c], str(row[c])) for c in SKILL_COLS]
            # Frame as a job description to align with occupation embedding space
            text = (
                f"A professional with skills in {', '.join(skill_names)}. "
                + ' '.join(skill_descs)
            )
            texts.append(text)
        return self.model.encode(texts, show_progress_bar=True, batch_size=self.batch_size)

    def encode_occupations(self, occ_df: pd.DataFrame) -> list:
        """Encode occupations using name + group + career area + description."""
        texts = (
            occ_df['OCCUPATION_NAME'].astype(str) + ' | ' +
            occ_df['OCCUPATION_GROUP_NAME'].astype(str) + ' | ' +
            occ_df['CAREER_AREA_NAME'].astype(str) + ' | ' +
            occ_df['OCCUPATION_DESCRIPTION'].astype(str)
        ).tolist()
        return self.model.encode(texts, show_progress_bar=True, batch_size=self.batch_size)

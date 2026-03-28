import pandas as pd
import numpy as np
import logging
from pathlib import Path
from common import config, utils, seed, preprocessing, metrics
from sbert_model.features import SBERTFeatureExtractor
from sbert_model.model import SBERTMatcher

seed.set_seed(config.SEED)
utils.setup_logging()

# Load data
df_train = preprocessing.load_data(config.RAW_DATA_DIR, 'Train.csv')
occ_df = preprocessing.load_data(config.RAW_DATA_DIR, 'Occupations.csv')

# Feature extraction
sbert = SBERTFeatureExtractor()
skill_embs = sbert.encode_skills(df_train)
occ_embs = sbert.encode_occupations(occ_df, desc_col='description')

matcher = SBERTMatcher(occ_embs, occ_df['Occupation'].tolist())

# Prepare targets
y_true = df_train[[f'occ_{i}' for i in range(1, 6)]].values.tolist()

# Predict
y_pred = matcher.predict_topk(skill_embs, k=5)

# Evaluate
score = metrics.mapk(y_true, y_pred, k=5)
logging.info(f'SBERT mAP@5: {score:.5f}')

# Save model
utils.save_pickle(matcher, config.PROCESSED_DATA_DIR / 'sbert_matcher.pkl')

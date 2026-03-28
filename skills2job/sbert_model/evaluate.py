import logging
import numpy as np
from sklearn.model_selection import train_test_split
from common import config, utils, seed, preprocessing, metrics
from sbert_model.features import SBERTFeatureExtractor
from sbert_model.model import SBERTMatcher

seed.set_seed(config.SEED)
utils.setup_logging()

df_train = preprocessing.load_data(config.RAW_DATA_DIR, 'Train.csv')
occ_df   = preprocessing.load_data(config.RAW_DATA_DIR, 'Occupations.csv')
skill_df = preprocessing.load_data(config.RAW_DATA_DIR, 'Skills.csv')

skill_lookup = {
    row['ID']: f"{row['NAME']} | {row['CATEGORY_NAME']} | {row['DESCRIPTION']}"
    for _, row in skill_df.iterrows()
}

df_fit, df_val = train_test_split(df_train, test_size=0.2, random_state=config.SEED)
df_fit = df_fit.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)

sbert   = SBERTFeatureExtractor()
occ_emb = sbert.encode_occupations(occ_df)
occ_ids = occ_df['ID'].tolist()

val_emb = sbert.encode_skills(df_val, skill_lookup)

matcher = SBERTMatcher(occ_emb, occ_ids)
matcher.fit_cooccurrence(df_fit)

y_true = df_val[[f'occ_{i}' for i in range(1, 6)]].values.tolist()

for alpha in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]:
    y_pred = matcher.predict_topk(val_emb, df_val, k=5, alpha=alpha)
    score = metrics.mapk(y_true, y_pred, k=5)
    logging.info(f'alpha={alpha:.1f} -> validation mAP@5: {score:.5f}')

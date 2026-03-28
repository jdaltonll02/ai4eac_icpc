import sys
import logging
import pandas as pd
from common import config, utils, seed, preprocessing, metrics
from sbert_model.features import SBERTFeatureExtractor
from sbert_model.model import SBERTMatcher

seed.set_seed(config.SEED)
utils.setup_logging()

logging.info('=== SBERT train start ===')
logging.info(f'Python: {sys.version}')

logging.info('Loading data...')
df_train = preprocessing.load_data(config.RAW_DATA_DIR, 'Train.csv')
occ_df   = preprocessing.load_data(config.RAW_DATA_DIR, 'Occupations.csv')
skill_df = preprocessing.load_data(config.RAW_DATA_DIR, 'Skills.csv')
logging.info(f'Train: {df_train.shape} | Occupations: {occ_df.shape} | Skills: {skill_df.shape}')

skill_lookup = {
    row['ID']: f"{row['NAME']} | {row['CATEGORY_NAME']} | {row['DESCRIPTION']}"
    for _, row in skill_df.iterrows()
}
logging.info(f'Skill lookup built: {len(skill_lookup)} entries')


# Hyperparameters
BATCH_SIZE = 64  # for encoding
ALPHA = 0.6      # blend weight for cosine similarity
MODEL_NAME = 'all-mpnet-base-v2'

logging.info(f'Loading SBERT model (may download on first run)... [model={MODEL_NAME}, batch_size={BATCH_SIZE}]')
sbert = SBERTFeatureExtractor(model_name=MODEL_NAME, batch_size=BATCH_SIZE)
logging.info('SBERT model loaded')

logging.info('Encoding skills...')
skill_embs = sbert.encode_skills(df_train, skill_lookup)
logging.info(f'Skill embeddings: {skill_embs.shape}')

logging.info('Encoding occupations...')
occ_embs = sbert.encode_occupations(occ_df)
logging.info(f'Occupation embeddings: {occ_embs.shape}')

occ_ids = occ_df['ID'].tolist()

logging.info('Fitting co-occurrence matrix...')
matcher = SBERTMatcher(occ_embs, occ_ids)
matcher.fit_cooccurrence(df_train)
logging.info('Co-occurrence matrix built')


logging.info(f'Predicting on train set... [alpha={ALPHA}]')
y_true = df_train[[f'occ_{i}' for i in range(1, 6)]].values.tolist()
y_pred = matcher.predict_topk(skill_embs, df_train, k=5, alpha=ALPHA)

score = metrics.mapk(y_true, y_pred, k=5)
logging.info(f'SBERT mAP@5: {score:.5f}')

logging.info('Saving matcher...')
utils.save_pickle((matcher, skill_lookup), config.PROCESSED_DATA_DIR / 'sbert_matcher.pkl')
logging.info('=== SBERT train complete ===')

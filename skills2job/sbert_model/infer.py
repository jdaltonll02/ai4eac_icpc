import pandas as pd
import logging
from common import config, utils, seed, preprocessing
from sbert_model.features import SBERTFeatureExtractor
from sbert_model.model import SBERTMatcher

seed.set_seed(config.SEED)
utils.setup_logging()

df_test = preprocessing.load_data(config.RAW_DATA_DIR, 'Test.csv')
matcher, skill_lookup = utils.load_pickle(config.PROCESSED_DATA_DIR / 'sbert_matcher.pkl')

sbert = SBERTFeatureExtractor()
skill_embs = sbert.encode_skills(df_test, skill_lookup)

y_pred = matcher.predict_topk(skill_embs, df_test, k=5)

df_sub = pd.DataFrame({'ID': df_test['ID']})
for i in range(5):
    df_sub[f'occ_{i+1}'] = [row[i] for row in y_pred]

utils.save_submission(df_sub, config.SUBMISSION_DIR / 'sbert_submission.csv')
logging.info('SBERT submission saved.')

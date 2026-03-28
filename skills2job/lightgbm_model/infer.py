import pandas as pd
import logging
from pathlib import Path
from common import config, utils, seed, preprocessing
from lightgbm_model.features import LightGBMFeatureExtractor

seed.set_seed(config.SEED)
utils.setup_logging()

df_test = preprocessing.load_data(config.RAW_DATA_DIR, 'Test.csv')
df_skills = preprocessing.load_data(config.RAW_DATA_DIR, 'Skills.csv')
all_skills = df_skills['ID'].unique().tolist()
fe = LightGBMFeatureExtractor(all_skills)
X_test = fe.transform(df_test)

clf = utils.load_pickle(config.PROCESSED_DATA_DIR / 'lgbm_classifier.pkl')
idx2occ = utils.load_pickle(config.PROCESSED_DATA_DIR / 'lgbm_idx2occ.pkl')

y_pred_idx = clf.predict(X_test, top_k=5)
y_pred = [[idx2occ[i] for i in row] for row in y_pred_idx]

sub = pd.DataFrame({'ID': df_test['ID']})
for i in range(5):
    sub[f'occ_{i+1}'] = [row[i] for row in y_pred]

output_path = Path(__file__).parent / 'submission.csv'
sub.to_csv(output_path, index=False)
logging.info(f'LightGBM submission saved to {output_path}')

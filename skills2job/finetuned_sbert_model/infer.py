import logging
import torch
import pandas as pd
from safetensors.torch import load_file
from pathlib import Path
from sentence_transformers import SentenceTransformer

from common import config, utils, seed, preprocessing
from finetuned_sbert_model.dataset import build_skill_text

seed.set_seed(config.SEED)
utils.setup_logging()

logging.info('=== Fine-tuned SBERT inference start ===')

df_test = preprocessing.load_data(config.RAW_DATA_DIR, 'Test.csv')
matcher, skill_lookup, occ_lookup = utils.load_pickle(
    config.PROCESSED_DATA_DIR / 'finetuned_sbert_matcher.pkl'
)

checkpoint_path = Path('/data/hf_cache/jgibson2/finetuned_sbert') / 'checkpoint-245'
logging.info('Loading base model and applying fine-tuned weights...')
model = SentenceTransformer('all-mpnet-base-v2')
if checkpoint_path.exists():
    state_dict = load_file(str(checkpoint_path / 'model.safetensors'), device='cpu')
    model[0].auto_model.load_state_dict(state_dict, strict=False)
    logging.info(f'Loaded fine-tuned weights from {checkpoint_path}')

test_texts = [build_skill_text(row, skill_lookup) for _, row in df_test.iterrows()]
test_embs  = model.encode(test_texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
logging.info(f'Test embeddings: {test_embs.shape}')

y_pred = matcher.predict_topk(test_embs, df_test, k=5)

df_sub = pd.DataFrame({'ID': df_test['ID']})
for i in range(5):
    df_sub[f'occ_{i+1}'] = [row[i] for row in y_pred]

utils.save_submission(df_sub, config.SUBMISSION_DIR / 'finetuned_sbert_submission.csv')
logging.info('Fine-tuned SBERT submission saved.')
logging.info('=== Fine-tuned SBERT inference complete ===')

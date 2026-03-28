import logging
import pandas as pd
from sentence_transformers import SentenceTransformer

from common import config, utils, seed, preprocessing
from finetuned_sbert_model.dataset import build_skill_text

seed.set_seed(config.SEED)
utils.setup_logging()

logging.info('=== Cross-encoder inference start ===')

df_test = preprocessing.load_data(config.RAW_DATA_DIR, 'Test.csv')
matcher, cross_encoder, skill_lookup, occ_lookup = utils.load_pickle(
    config.PROCESSED_DATA_DIR / 'crossencoder_matcher.pkl'
)

ft_model_path   = '/data/hf_cache/jgibson2/finetuned_sbert'
checkpoint_path = ft_model_path / 'checkpoint-245'
logging.info('Loading base model and applying fine-tuned weights...')
biencoder = SentenceTransformer('all-mpnet-base-v2')
if checkpoint_path.exists():
    from safetensors.torch import load_file
    state_dict = load_file(str(checkpoint_path / 'model.safetensors'), device='cpu')
    biencoder[0].auto_model.load_state_dict(state_dict, strict=False)
    logging.info(f'Loaded fine-tuned weights from {checkpoint_path}')

test_texts = [build_skill_text(row, skill_lookup) for _, row in df_test.iterrows()]
test_embs  = biencoder.encode(test_texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
logging.info(f'Test embeddings: {test_embs.shape}')

candidates = matcher.predict_topk_candidates(test_embs, df_test, k=20)

logging.info('Re-ranking with cross-encoder...')
y_pred = []
for i, (_, row) in enumerate(df_test.iterrows()):
    skill_text = test_texts[i]
    cands      = candidates[i]
    pairs      = [[skill_text, occ_lookup.get(c, str(c))] for c in cands]
    ce_scores  = cross_encoder.predict(pairs, show_progress_bar=False)
    ranked     = [c for _, c in sorted(zip(ce_scores, cands), reverse=True)]
    y_pred.append(ranked[:5])

df_sub = pd.DataFrame({'ID': df_test['ID']})
for i in range(5):
    df_sub[f'occ_{i+1}'] = [row[i] for row in y_pred]

utils.save_submission(df_sub, config.SUBMISSION_DIR / 'crossencoder_submission.csv')
logging.info('Cross-encoder submission saved.')
logging.info('=== Cross-encoder inference complete ===')

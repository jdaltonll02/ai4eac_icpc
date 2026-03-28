import logging
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

from common import config, utils, seed, preprocessing, metrics
from finetuned_sbert_model.dataset import build_skill_lookup, build_occ_lookup, build_skill_text
from finetuned_sbert_model.model import FinetunedSBERTMatcher

seed.set_seed(config.SEED)
utils.setup_logging()

logging.info('=== Fine-tuned SBERT evaluate start ===')

df_train = preprocessing.load_data(config.RAW_DATA_DIR, 'Train.csv')
occ_df   = preprocessing.load_data(config.RAW_DATA_DIR, 'Occupations.csv')
skill_df = preprocessing.load_data(config.RAW_DATA_DIR, 'Skills.csv')

skill_lookup = build_skill_lookup(skill_df)
occ_lookup   = build_occ_lookup(occ_df)
occ_ids      = occ_df['ID'].tolist()

df_fit, df_val = train_test_split(df_train, test_size=0.1, random_state=config.SEED)
df_fit = df_fit.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)

ft_model_path   = '/data/hf_cache/jgibson2/finetuned_sbert'
checkpoint_path = ft_model_path / 'checkpoint-245'

logging.info('Loading base model and applying fine-tuned weights...')
model = SentenceTransformer('all-mpnet-base-v2')
if checkpoint_path.exists():
    from safetensors.torch import load_file
    import torch
    state_dict = load_file(str(checkpoint_path / 'model.safetensors'), device='cpu')
    model[0].auto_model.load_state_dict(state_dict, strict=False)
    logging.info(f'Loaded fine-tuned weights from {checkpoint_path}')
else:
    logging.warning('Checkpoint not found, using base model weights')

logging.info('Encoding occupations...')
occ_embs = model.encode(
    [occ_lookup[oid] for oid in occ_ids],
    batch_size=64, show_progress_bar=True, convert_to_numpy=True
)

matcher = FinetunedSBERTMatcher(occ_embs, occ_ids)
matcher.fit_cooccurrence(df_fit)

logging.info('Encoding validation skills...')
val_texts = [build_skill_text(row, skill_lookup) for _, row in df_val.iterrows()]
val_embs  = model.encode(val_texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)

y_true = df_val[[f'occ_{i}' for i in range(1, 6)]].values.tolist()
for alpha in [1.0, 0.8, 0.6, 0.5]:
    y_pred = matcher.predict_topk(val_embs, df_val, k=5, alpha=alpha)
    score  = metrics.mapk(y_true, y_pred, k=5)
    logging.info(f'alpha={alpha:.1f} -> val mAP@5: {score:.5f}')

logging.info('Saving matcher...')
utils.save_pickle(
    (matcher, skill_lookup, occ_lookup),
    config.PROCESSED_DATA_DIR / 'finetuned_sbert_matcher.pkl'
)
logging.info('=== Fine-tuned SBERT evaluate complete ===')

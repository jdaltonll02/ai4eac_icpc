import sys
import logging
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers.cross_encoder.evaluation import CERerankingEvaluator
from sklearn.model_selection import train_test_split

from common import config, utils, seed, preprocessing, metrics
from finetuned_sbert_model.dataset import build_skill_lookup, build_occ_lookup, build_skill_text
from finetuned_sbert_model.model import FinetunedSBERTMatcher

seed.set_seed(config.SEED)
utils.setup_logging()

logging.info('=== Cross-encoder train start ===')
logging.info(f'Python: {sys.version}')

n_gpus = torch.cuda.device_count()
logging.info(f'GPUs available: {n_gpus}')

# ── Data ──────────────────────────────────────────────────────────────────────
logging.info('Loading data...')
df_train = preprocessing.load_data(config.RAW_DATA_DIR, 'Train.csv')
occ_df   = preprocessing.load_data(config.RAW_DATA_DIR, 'Occupations.csv')
skill_df = preprocessing.load_data(config.RAW_DATA_DIR, 'Skills.csv')

skill_lookup = build_skill_lookup(skill_df)
occ_lookup   = build_occ_lookup(occ_df)
occ_ids      = occ_df['ID'].tolist()

df_fit, df_val = train_test_split(df_train, test_size=0.1, random_state=config.SEED)
df_fit = df_fit.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)

# ── Load fine-tuned bi-encoder to generate candidates ─────────────────────────
from pathlib import Path
ft_model_path = Path('/data/hf_cache/jgibson2/finetuned_sbert')
checkpoint_path = ft_model_path / 'checkpoint-245'
logging.info('Loading base model and applying fine-tuned weights...')
biencoder = SentenceTransformer('all-mpnet-base-v2')
if checkpoint_path.exists():
    from safetensors.torch import load_file
    state_dict = load_file(str(checkpoint_path / 'model.safetensors'), device='cpu')
    biencoder[0].auto_model.load_state_dict(state_dict, strict=False)
    logging.info(f'Loaded fine-tuned weights from {checkpoint_path}')

occ_embs = biencoder.encode(
    [occ_lookup[oid] for oid in occ_ids],
    batch_size=64, show_progress_bar=True, convert_to_numpy=True
)
matcher = FinetunedSBERTMatcher(occ_embs, occ_ids)
matcher.fit_cooccurrence(df_fit)

# ── Build cross-encoder training samples ──────────────────────────────────────
# For each training row: positives = true occs, negatives = top-20 candidates minus positives
CANDIDATES_K = 20
logging.info(f'Generating top-{CANDIDATES_K} candidates for cross-encoder training...')

fit_texts = [build_skill_text(row, skill_lookup) for _, row in df_fit.iterrows()]
fit_embs  = biencoder.encode(fit_texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
candidates = matcher.predict_topk_candidates(fit_embs, df_fit, k=CANDIDATES_K)

OCC_COLS = [f'occ_{i}' for i in range(1, 6)]
train_samples = []

from sentence_transformers import InputExample
for i, (_, row) in enumerate(df_fit.iterrows()):
    skill_text = fit_texts[i]
    positives  = set(row[c] for c in OCC_COLS)
    for cand_occ in candidates[i]:
        label = 1 if cand_occ in positives else 0
        occ_text = occ_lookup.get(cand_occ, str(cand_occ))
        train_samples.append(InputExample(texts=[skill_text, occ_text], label=float(label)))

logging.info(f'Cross-encoder training samples: {len(train_samples)} '
             f'(pos: {sum(s.label==1 for s in train_samples)}, '
             f'neg: {sum(s.label==0 for s in train_samples)})')

# ── Cross-encoder model ───────────────────────────────────────────────────────
logging.info('Initialising cross-encoder...')
cross_encoder = CrossEncoder(
    'cross-encoder/ms-marco-MiniLM-L-6-v2',
    num_labels=1,
    max_length=512,
    device='cuda' if torch.cuda.is_available() else 'cpu'
)

# Patch: Attach config attribute if missing (for compatibility with fit)
if not hasattr(cross_encoder, "config") and hasattr(cross_encoder.model, "config"):
    cross_encoder.config = cross_encoder.model.config

# Multi-GPU
if n_gpus > 1:
    logging.info(f'Using DataParallel across {n_gpus} GPUs')
    cross_encoder.model = torch.nn.DataParallel(cross_encoder.model)

# ── Train ─────────────────────────────────────────────────────────────────────
batch_size  = 32 * max(n_gpus, 1)
num_epochs  = 3
warmup_steps = int(len(train_samples) / batch_size * num_epochs * 0.1)
logging.info(f'Epochs: {num_epochs} | Batch: {batch_size} | Warmup: {warmup_steps}')

cross_encoder.fit(
    train_dataloader=DataLoader(train_samples, shuffle=True, batch_size=batch_size),
    epochs=num_epochs,
    warmup_steps=warmup_steps,
    optimizer_params={'lr': 2e-5},
    show_progress_bar=True,
    use_amp=True,
)

# ── Save ──────────────────────────────────────────────────────────────────────
ce_path = config.PROCESSED_DATA_DIR / 'crossencoder'
cross_encoder.save(str(ce_path))
logging.info(f'Cross-encoder saved to {ce_path}')

# ── Evaluate on validation set ────────────────────────────────────────────────
logging.info('Evaluating on validation set...')
val_texts = [build_skill_text(row, skill_lookup) for _, row in df_val.iterrows()]
val_embs  = biencoder.encode(val_texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
val_candidates = matcher.predict_topk_candidates(val_embs, df_val, k=CANDIDATES_K)

y_true = df_val[[f'occ_{i}' for i in range(1, 6)]].values.tolist()

# Re-rank with cross-encoder
y_pred_reranked = []
for i, (_, row) in enumerate(df_val.iterrows()):
    skill_text = val_texts[i]
    cands      = val_candidates[i]
    pairs      = [[skill_text, occ_lookup.get(c, str(c))] for c in cands]
    ce_scores  = cross_encoder.predict(pairs, show_progress_bar=False)
    ranked     = [c for _, c in sorted(zip(ce_scores, cands), reverse=True)]
    y_pred_reranked.append(ranked[:5])

score = metrics.mapk(y_true, y_pred_reranked, k=5)
logging.info(f'Cross-encoder re-ranked val mAP@5: {score:.5f}')

# Baseline (bi-encoder only top-5)
y_pred_bienc = matcher.predict_topk(val_embs, df_val, k=5)
score_bienc  = metrics.mapk(y_true, y_pred_bienc, k=5)
logging.info(f'Bi-encoder only val mAP@5: {score_bienc:.5f}')

utils.save_pickle(
    (matcher, cross_encoder, skill_lookup, occ_lookup),
    config.PROCESSED_DATA_DIR / 'crossencoder_matcher.pkl'
)
logging.info('=== Cross-encoder train complete ===')

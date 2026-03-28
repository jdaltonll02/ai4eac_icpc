import pandas as pd
import numpy as np
from pathlib import Path
from common import config, utils, metrics, preprocessing

# Load validation predictions and true labels
# Assumes validation indices and predictions are saved during training
val_idx_path = Path(config.PROCESSED_DATA_DIR) / 'lgbm_val_idx.npy'
y_val_pred_path = Path(config.PROCESSED_DATA_DIR) / 'lgbm_val_pred.npy'
y_val_true_path = Path(config.PROCESSED_DATA_DIR) / 'lgbm_val_true.npy'

if not (val_idx_path.exists() and y_val_pred_path.exists() and y_val_true_path.exists()):
    raise FileNotFoundError('Validation indices or predictions not found. Please ensure training saves these files.')

val_idx = np.load(val_idx_path)
y_val_pred = np.load(y_val_pred_path)
y_val_true = np.load(y_val_true_path, allow_pickle=True)

# y_val_pred: shape (num_samples, top_k), contains predicted occupation indices
# y_val_true: shape (num_samples, 5), contains true occupation ids for each sample

# If idx2occ mapping exists, convert indices to occupation IDs
idx2occ_path = Path(config.PROCESSED_DATA_DIR) / 'lgbm_idx2occ.pkl'
if idx2occ_path.exists():
    idx2occ = utils.load_pickle(idx2occ_path)
    y_val_pred = np.vectorize(idx2occ.get)(y_val_pred)

score = metrics.mapk(y_val_true.tolist(), y_val_pred.tolist(), k=5)
print(f"LightGBM Validation mAP@5: {score:.5f}")

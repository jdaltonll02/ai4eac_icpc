import os
import argparse
import numpy as np
import pandas as pd
import torch
import joblib
import yaml
from sklearn.model_selection import KFold

from model import TwoTowerModel
from infer import build_freq_index, freq_scores_for_row
from train import build_model


def mapk(true_list, pred_list, k=5):
    score = 0.0
    for t, p in zip(true_list, pred_list):
        hits, avg_prec = 0, 0.0
        for i, pred in enumerate(p[:k]):
            if pred in t:
                hits += 1
                avg_prec += hits / (i + 1)
        avg_prec /= min(len(t), k)
        score += avg_prec
    return score / len(true_list)


def minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + 1e-8)


def main():
    parser = argparse.ArgumentParser(description='Evaluate ensemble with 5-fold CV')
    parser.add_argument('--model_dir', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models'))
    parser.add_argument('--data', type=str, default=None)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--folds', type=int, default=5)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.data is None:
        args.data = os.path.join(base_dir, '../../data/raw/Train.csv')
    if args.config is None:
        args.config = os.path.join(base_dir, 'config.yml')

    with open(args.config) as f:
        config = yaml.safe_load(f)

    meta = joblib.load(os.path.join(args.model_dir, 'feature_metadata.pkl'))
    model = build_model(meta, config)
    model.load_state_dict(torch.load(
        os.path.join(args.model_dir, 'twotower_profile_model.pt'), map_location='cpu'))
    model.eval()

    skill_cols = meta['skill_cols']
    idx2occ = meta['idx2occ']
    n_occs = meta['n_occs']
    all_occs = [idx2occ[i] for i in range(n_occs)]

    all_occ_ids = torch.arange(n_occs)
    with torch.no_grad():
        all_job_embs = model.get_job_embedding(all_occ_ids)

    train = pd.read_csv(args.data)
    occ_cols = [c for c in train.columns if c.startswith('occ_')]

    alphas = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]
    alpha_scores = {a: [] for a in alphas}

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=42)
    for fold, (tr_idx, val_idx) in enumerate(kf.split(train)):
        tr_df = train.iloc[tr_idx]
        val_df = train.iloc[val_idx]
        s2o, skill_df_count, g_counts, N = build_freq_index(tr_df, skill_cols, occ_cols)

        neural_all, freq_all, trues = [], [], []
        for _, row in val_df.iterrows():
            row_skills = [str(s) for s in row[skill_cols]]
            skill_ids = torch.LongTensor([[meta['skill2idx'].get(s, 0) for s in row_skills]])
            with torch.no_grad():
                u = model.get_user_embedding(skill_ids)
                ns = (u * all_job_embs).sum(dim=1).cpu().numpy()
            fs = freq_scores_for_row(row_skills, s2o, skill_df_count, N, all_occs)
            neural_all.append(ns)
            freq_all.append(fs)
            trues.append([str(o) for o in row[occ_cols]])

        for alpha in alphas:
            preds = []
            for ns, fs in zip(neural_all, freq_all):
                combined = alpha * minmax(ns) + (1 - alpha) * minmax(fs)
                topk = np.argsort(combined)[::-1][:5]
                preds.append([all_occs[i] for i in topk])
            alpha_scores[alpha].append(mapk(trues, preds))

        fold_best_alpha = max(alphas, key=lambda a: alpha_scores[a][-1])
        print(f"Fold {fold+1}: best alpha={fold_best_alpha:.1f}, "
              f"MAP@5={alpha_scores[fold_best_alpha][-1]:.4f}")

    print(f"\n{'Alpha':>6}  {'CV MAP@5':>10}  {'Std':>8}")
    print("-" * 30)
    for a in alphas:
        mean = np.mean(alpha_scores[a])
        std = np.std(alpha_scores[a])
        marker = ' <-- best' if a == max(alphas, key=lambda x: np.mean(alpha_scores[x])) else ''
        print(f"{a:>6.1f}  {mean:>10.4f}  {std:>8.4f}{marker}")


if __name__ == '__main__':
    main()

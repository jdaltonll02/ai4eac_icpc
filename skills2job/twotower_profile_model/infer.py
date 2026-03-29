import os
import argparse
import numpy as np
import pandas as pd
import torch
import joblib
import yaml
from collections import defaultdict, Counter

from model import TwoTowerModel


def load_model(model_path, metadata, config):
    model = TwoTowerModel(
        n_skills=metadata['n_skills'],
        n_occs=metadata['n_occs'],
        emb_dim=config['emb_dim'],
        hidden_dim=config['hidden_dim'],
        output_dim=config['output_dim'],
        dropout=config['dropout'],
        n_heads=config.get('n_heads', 4),
    )
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model


def build_freq_index(train_df, skill_cols, occ_cols):
    skill_df_count = Counter()
    s2o = defaultdict(Counter)
    g_counts = Counter()
    for _, row in train_df.iterrows():
        for skill in set(row[skill_cols]):
            skill_df_count[skill] += 1
        for occ in row[occ_cols]:
            g_counts[str(occ)] += 1
            for skill in row[skill_cols]:
                s2o[skill][str(occ)] += 1
    return s2o, skill_df_count, g_counts, len(train_df)


def freq_scores_for_row(row_skills, s2o, skill_df_count, N, all_occs):
    occ_to_idx = {o: i for i, o in enumerate(all_occs)}
    scores = np.zeros(len(all_occs), dtype=np.float32)
    for skill in row_skills:
        if skill in s2o:
            idf = np.log(N / (skill_df_count[skill] + 1))
            for occ, cnt in s2o[skill].items():
                if occ in occ_to_idx:
                    scores[occ_to_idx[occ]] += cnt * idf
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_dir', type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models'))
    parser.add_argument('--data', type=str, default=None)
    parser.add_argument('--train_data', type=str, default=None)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--alpha', type=float, default=0.6)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    if args.data is None:
        args.data = os.path.join(base_dir, '../../data/raw/Test.csv')
    if args.train_data is None:
        args.train_data = os.path.join(base_dir, '../../data/raw/Train.csv')
    if args.output is None:
        args.output = os.path.join(args.model_dir, 'submission.csv')
    if args.config is None:
        args.config = os.path.join(base_dir, 'config.yml')

    with open(args.config) as f:
        config = yaml.safe_load(f)

    metadata = joblib.load(os.path.join(args.model_dir, 'feature_metadata.pkl'))
    model = load_model(os.path.join(args.model_dir, 'twotower_profile_model.pt'), metadata, config)

    skill2idx = metadata['skill2idx']
    unseen_to_idx = metadata.get('unseen_to_idx', {})
    idx2occ = metadata['idx2occ']
    skill_cols = metadata['skill_cols']
    n_occs = metadata['n_occs']
    all_occs = [idx2occ[i] for i in range(n_occs)]

    def skill_to_idx(s):
        s = str(s)
        return skill2idx.get(s, unseen_to_idx.get(s, 0))

    all_occ_ids = torch.arange(n_occs)
    with torch.no_grad():
        all_job_embs = model.get_job_embedding(all_occ_ids)

    train_df = pd.read_csv(args.train_data)
    occ_cols = [c for c in train_df.columns if c.startswith('occ_')]
    s2o, skill_df_count, g_counts, N = build_freq_index(train_df, skill_cols, occ_cols)
    global_top5 = [o for o, _ in g_counts.most_common(5)]

    def minmax(x):
        lo, hi = x.min(), x.max()
        return (x - lo) / (hi - lo + 1e-8)

    test_df = pd.read_csv(args.data)
    submission_rows = []

    for _, row in test_df.iterrows():
        row_skills = [str(s) for s in row[skill_cols]]
        skill_ids = torch.LongTensor([[skill_to_idx(s) for s in row_skills]])

        with torch.no_grad():
            u_emb = model.get_user_embedding(skill_ids)
            neural = (u_emb * all_job_embs).sum(dim=1).cpu().numpy()

        freq = freq_scores_for_row(row_skills, s2o, skill_df_count, N, all_occs)
        combined = args.alpha * minmax(neural) + (1 - args.alpha) * minmax(freq)
        topk = np.argsort(combined)[::-1][:5]
        top_occs = [all_occs[i] for i in topk]

        for o in global_top5:
            if len(top_occs) >= 5:
                break
            if o not in top_occs:
                top_occs.append(o)

        submission_rows.append([row['ID']] + top_occs)

    submission_df = pd.DataFrame(submission_rows, columns=['ID', 'occ_1', 'occ_2', 'occ_3', 'occ_4', 'occ_5'])
    submission_df.to_csv(args.output, index=False)
    print(f'Saved submission to {args.output} (alpha={args.alpha})')


if __name__ == '__main__':
    main()

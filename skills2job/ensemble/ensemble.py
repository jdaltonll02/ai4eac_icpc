import pandas as pd
from pathlib import Path
from common import config, utils

def load_submission(name):
    return pd.read_csv(config.SUBMISSION_DIR / name)

def ensemble_submissions(sub_files, weights=None):
    dfs = [load_submission(f) for f in sub_files]
    ids = dfs[0]['ID']
    occ_lists = [df[[f'occ_{i+1}' for i in range(5)]].values for df in dfs]
    n_models = len(dfs)
    weights = weights or [1.0] * n_models
    weights = [float(w) / sum(weights) for w in weights]
    final_preds = []
    for i in range(len(ids)):
        occ_counter = {}
        for m, occs in enumerate(occ_lists):
            for rank, occ in enumerate(occs[i]):
                occ_counter[occ] = occ_counter.get(occ, 0) + weights[m] * (5 - rank)
        top5 = [k for k, _ in sorted(occ_counter.items(), key=lambda x: -x[1])[:5]]
        final_preds.append(top5)
    sub = pd.DataFrame({'ID': ids})
    for i in range(5):
        sub[f'occ_{i+1}'] = [row[i] for row in final_preds]
    return sub

def main():
    sub_files = [
        'sbert_submission.csv',
        'lgbm_submission.csv',
        'lgbm_ranker_submission.csv',
        'ncf_submission.csv'
    ]
    sub = ensemble_submissions(sub_files)
    utils.save_submission(sub, config.SUBMISSION_DIR / 'ensemble_submission.csv')

if __name__ == '__main__':
    main()

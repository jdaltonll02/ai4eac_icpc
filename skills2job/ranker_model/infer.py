import pandas as pd
import numpy as np
from pathlib import Path
from common import config, utils, seed, preprocessing
from ranker_model.features import RankerFeatureExtractor

df_test = preprocessing.load_data(config.RAW_DATA_DIR, 'Test.csv')
df_skills = preprocessing.load_data(config.RAW_DATA_DIR, 'Skills.csv')
df_occupations = preprocessing.load_data(config.RAW_DATA_DIR, 'Occupations.csv')

all_skills = df_skills['ID'].unique().tolist()
all_occs = df_occupations['ID'].unique().tolist()
occ2idx = {occ: i for i, occ in enumerate(all_occs)}
idx2occ = utils.load_pickle(config.PROCESSED_DATA_DIR / 'lgbm_ranker_idx2occ.pkl')






# --- Baseline-style candidate generation and feature engineering for inference ---
import pandas as pd
import numpy as np
import math
from collections import Counter, defaultdict
from pathlib import Path
from common import config, utils, preprocessing

skill_cols = [f'skill_{i}' for i in range(1, 6)]

def build_artifacts(source_df):
    skill_occ = defaultdict(Counter)
    pair_occ = defaultdict(Counter)
    combo_occ = defaultdict(Counter)
    occ_counter = Counter()
    occ_skills = defaultdict(set)
    occ_cols = [f'occ_{i}' for i in range(1, 6)]
    for row in source_df.itertuples(index=False):
        qskills = sorted({getattr(row, c) for c in skill_cols if getattr(row, c) != "unknown"})
        true_occs = [getattr(row, c) for c in occ_cols if hasattr(row, c) and getattr(row, c) != "unknown"]
        if not qskills or not true_occs:
            continue
        for occ in true_occs:
            combo_occ[tuple(qskills)][occ] += 1
        for i, s1 in enumerate(qskills):
            for s2 in qskills[i + 1 :]:
                for occ in true_occs:
                    pair_occ[(s1, s2)][occ] += 1
        for skill in qskills:
            for occ in true_occs:
                skill_occ[skill][occ] += 1
                occ_counter[occ] += 1
                occ_skills[occ].add(skill)
    total_pairs = max(sum(sum(v.values()) for v in skill_occ.values()), 1)
    skill_df = {skill: len(cnts) for skill, cnts in skill_occ.items()}
    skill_weights = {
        skill: math.log((1 + total_pairs) / (1 + df)) + 1.0
        for skill, df in skill_df.items()
    }
    occ_prior_local = {
        occ: cnt / max(sum(occ_counter.values()), 1)
        for occ, cnt in occ_counter.items()
    }
    global_rank = [occ for occ, _ in occ_counter.most_common()]
    return {
        "skill_occ": skill_occ,
        "pair_occ": pair_occ,
        "combo_occ": combo_occ,
        "occ_skills": occ_skills,
        "skill_weights": skill_weights,
        "occ_prior": occ_prior_local,
        "global_rank": global_rank,
    }

def get_candidates(qskills, artifacts, top_k):
    qskills = sorted({skill for skill in qskills if skill != "unknown"})
    scores = defaultdict(float)
    combo_hits = artifacts["combo_occ"].get(tuple(qskills))
    if combo_hits:
        for occ, cnt in combo_hits.items():
            scores[occ] += 20.0 + 2.0 * math.log(1.0 + cnt)
    for i, s1 in enumerate(qskills):
        for s2 in qskills[i + 1 :]:
            for occ, cnt in artifacts["pair_occ"].get((s1, s2), {}).items():
                scores[occ] += 1.25 * math.log(1.0 + cnt)
    for skill in qskills:
        occ_hits = artifacts["skill_occ"].get(skill)
        if not occ_hits:
            continue
        total = sum(occ_hits.values())
        weight = artifacts["skill_weights"].get(skill, 1.0)
        for occ, cnt in occ_hits.items():
            local_rate = (cnt + 1.0) / (total + 1.0)
            scores[occ] += weight * math.log(1.0 + cnt) + 0.3 * math.log(local_rate + 1e-12)
    for occ, p in artifacts["occ_prior"].items():
        scores[occ] += 0.03 * math.log(max(p, 1e-12))
    ranked = [occ for occ, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)]
    if len(ranked) < top_k:
        seen = set(ranked)
        ranked.extend([occ for occ in artifacts["global_rank"] if occ not in seen])
    return ranked[:top_k], scores

def main():
    df_test = preprocessing.load_data(config.RAW_DATA_DIR, 'Test.csv')
    df_train = preprocessing.load_data(config.RAW_DATA_DIR, 'Train.csv')
    artifacts = build_artifacts(df_train)
    ranker = utils.load_pickle(config.PROCESSED_DATA_DIR / 'lgbm_ranker.pkl')
    top_k_candidates = 100
    preds = []
    for i, row in enumerate(df_test.itertuples(index=False)):
        qskills = [str(getattr(row, c)) for c in skill_cols]
        candidates, cand_scores = get_candidates(qskills, artifacts, top_k_candidates)
        qskill_set = set(qskills)
        features = []
        for rank_idx, occ in enumerate(candidates, start=1):
            overlap_count = len(qskill_set.intersection(artifacts["occ_skills"].get(occ, set())))
            item = [
                rank_idx,
                float(cand_scores.get(occ, -50.0)),
                overlap_count,
                overlap_count / max(len(qskill_set), 1),
                len(qskill_set),
            ]
            features.append(item)
        features = np.array(features)
        scores = ranker.predict(features)
        top5 = np.argsort(scores)[::-1][:5]
        preds.append([candidates[idx] for idx in top5])
    sub = pd.DataFrame({
        'id': df_test['id'],
        'pred_1': [p[0] for p in preds],
        'pred_2': [p[1] for p in preds],
        'pred_3': [p[2] for p in preds],
        'pred_4': [p[3] for p in preds],
        'pred_5': [p[4] for p in preds],
    })
    sub.to_csv(config.SUBMISSION_PATH, index=False)

if __name__ == '__main__':
    main()

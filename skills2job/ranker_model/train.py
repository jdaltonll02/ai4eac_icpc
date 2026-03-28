
# --- Baseline-style candidate generation and feature engineering ---
import pandas as pd
import numpy as np
import math
import logging
from collections import Counter, defaultdict
from pathlib import Path
from common import config, utils, seed, preprocessing, metrics
from lightgbm import LGBMRanker

seed.set_seed(config.SEED)
utils.setup_logging()

df_train = preprocessing.load_data(config.RAW_DATA_DIR, 'Train.csv')
df_skills = preprocessing.load_data(config.RAW_DATA_DIR, 'Skills.csv')
df_occupations = preprocessing.load_data(config.RAW_DATA_DIR, 'Occupations.csv')

skill_cols = [f'skill_{i}' for i in range(1, 6)]
occ_cols = [f'occ_{i}' for i in range(1, 6)]

# --- Candidate generation helpers (from baseline) ---
def build_artifacts(source_df):
    skill_occ = defaultdict(Counter)
    pair_occ = defaultdict(Counter)
    combo_occ = defaultdict(Counter)
    occ_counter = Counter()
    occ_skills = defaultdict(set)
    for row in source_df.itertuples(index=False):
        qskills = sorted({getattr(row, c) for c in skill_cols if getattr(row, c) != "unknown"})
        true_occs = [getattr(row, c) for c in occ_cols if getattr(row, c) != "unknown"]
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

# --- Build candidate DataFrame for reranker ---
artifacts = build_artifacts(df_train)
top_k_candidates = 100
rows = []
group_sizes = []
for i, row in enumerate(df_train.itertuples(index=False)):
    qskills = [str(getattr(row, c)) for c in skill_cols]
    true_set = {str(getattr(row, c)) for c in occ_cols if str(getattr(row, c)) != "unknown"}
    candidates, cand_scores = get_candidates(qskills, artifacts, top_k_candidates)
    qskill_set = set(qskills)
    group_start = len(rows)
    for rank_idx, occ in enumerate(candidates, start=1):
        overlap_count = len(qskill_set.intersection(artifacts["occ_skills"].get(occ, set())))
        item = {
            "label": int(occ in true_set),
            "candidate_occ": occ,
            "cand_rank": rank_idx,
            "cand_score": float(cand_scores.get(occ, -50.0)),
            "overlap_count": overlap_count,
            "overlap_ratio": overlap_count / max(len(qskill_set), 1),
            "query_skill_count": len(qskill_set),
        }
        rows.append(item)
    group_sizes.append(len(rows) - group_start)
ranker_df = pd.DataFrame(rows)

# --- Train LGBMRanker ---
feature_cols = [c for c in ranker_df.columns if c not in ["label", "candidate_occ"]]
ranker = LGBMRanker(
    objective="lambdarank",
    metric="ndcg",
    n_estimators=350,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=30,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=42,
    force_row_wise=True,
    verbosity=-1,
)
ranker.fit(
    ranker_df[feature_cols],
    ranker_df["label"].astype(int),
    group=group_sizes,
)
utils.save_pickle(ranker, config.PROCESSED_DATA_DIR / 'lgbm_ranker.pkl')

import math
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from common import config, utils, seed, preprocessing

seed.set_seed(config.SEED)
utils.setup_logging()

SKILL_COLS = [f'skill_{i}' for i in range(1, 6)]
TOP_K_CANDIDATES = 100


def norm_id(x):
    if pd.isna(x):
        return "unknown"
    s = str(x).strip()
    if s.endswith(".0") and s.replace(".", "", 1).isdigit():
        s = s[:-2]
    return s


def get_candidates(qskills, artifacts, top_k):
    qskills = sorted({s for s in qskills if s != "unknown"})
    scores = defaultdict(float)
    combo_hits = artifacts["combo_occ"].get(tuple(qskills))
    if combo_hits:
        for occ, cnt in combo_hits.items():
            scores[occ] += 20.0 + 2.0 * math.log(1.0 + cnt)
    for i, s1 in enumerate(qskills):
        for s2 in qskills[i + 1:]:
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
        ranked.extend([o for o in artifacts["global_rank"] if o not in seen])
    return ranked[:top_k], scores


# --- Load ---
df_test = preprocessing.load_data(config.RAW_DATA_DIR, 'Test.csv')
for c in df_test.columns:
    df_test[c] = df_test[c].map(norm_id)

artifacts = utils.load_pickle(config.PROCESSED_DATA_DIR / 'lgbm_ranker_artifacts.pkl')
ranker = utils.load_pickle(config.PROCESSED_DATA_DIR / 'lgbm_ranker.pkl')
meta = utils.load_pickle(config.PROCESSED_DATA_DIR / 'lgbm_ranker_meta.pkl')
skill_label_map = meta["skill_label_map"]
occ_meta = meta["occ_meta"]
occ_label_maps = meta["occ_label_maps"]
occ_feature_cols = meta["occ_feature_cols"]
skill_meta = meta["skill_meta"]
occ_cat = meta["occ_cat"]
occ_sub = meta["occ_sub"]
occ_sw = meta["occ_sw"]
occ_lang = meta["occ_lang"]
feature_cols = meta["feature_cols"]

# --- Predict ---
submission_rows = []
for row in df_test.itertuples(index=False):
    qskills = [str(getattr(row, c)) for c in SKILL_COLS]
    candidates, cand_scores = get_candidates(qskills, artifacts, TOP_K_CANDIDATES)
    qskill_set = set(qskills)
    skill_slots = [skill_label_map.get(s, skill_label_map["unknown"]) for s in (qskills[:5] + ["unknown"] * 5)[:5]]

    q_categories, q_subcategories, q_is_software, q_is_language = Counter(), Counter(), 0, 0
    for s in qskills:
        if s in skill_meta.index:
            q_categories[str(skill_meta.at[s, "CATEGORY_NAME"])] += 1
            q_subcategories[str(skill_meta.at[s, "SUBCATEGORY_NAME"])] += 1
            if str(skill_meta.at[s, "IS_SOFTWARE"]).lower() in ("true", "1"):
                q_is_software += 1
            if str(skill_meta.at[s, "IS_LANGUAGE"]).lower() in ("true", "1"):
                q_is_language += 1

    pred_rows = []
    for rank_idx, occ in enumerate(candidates, start=1):
        occ_skill_set = artifacts["occ_skills"].get(occ, set())
        overlap_count = len(qskill_set.intersection(occ_skill_set))
        cat_overlap = sum((q_categories & occ_cat.get(occ, Counter())).values())
        subcat_overlap = sum((q_subcategories & occ_sub.get(occ, Counter())).values())
        item = {
            "candidate_occ": occ,
            "cand_rank": rank_idx,
            "cand_score": float(cand_scores.get(occ, -50.0)),
            "occ_prior_log": math.log(max(artifacts["occ_prior"].get(occ, 1e-12), 1e-12)),
            "overlap_count": overlap_count,
            "overlap_ratio": overlap_count / max(len(qskill_set), 1),
            "query_skill_count": len(qskill_set),
            "cat_overlap": cat_overlap,
            "subcat_overlap": subcat_overlap,
            "q_is_software": q_is_software,
            "q_is_language": q_is_language,
            "occ_is_software": occ_sw.get(occ, 0),
            "occ_is_language": occ_lang.get(occ, 0),
        }
        for i, enc in enumerate(skill_slots):
            item[f"skill_{i+1}_enc"] = enc
        for c in occ_feature_cols:
            v = str(occ_meta.at[occ, c]) if occ in occ_meta.index else "unknown"
            item[f"occ_{c.lower()}_enc"] = occ_label_maps[c].get(v, occ_label_maps[c]["unknown"])
        pred_rows.append(item)

    pred_df = pd.DataFrame(pred_rows)
    pred_df["score"] = ranker.predict(pred_df[feature_cols])
    top5 = pred_df.sort_values("score", ascending=False)["candidate_occ"].head(5).tolist()
    if len(top5) < 5:
        seen = set(top5)
        top5 += [o for o in artifacts["global_rank"] if o not in seen][:5 - len(top5)]
    submission_rows.append({"ID": str(row.ID), "occ_1": top5[0], "occ_2": top5[1], "occ_3": top5[2], "occ_4": top5[3], "occ_5": top5[4]})

sub = pd.DataFrame(submission_rows)[["ID", "occ_1", "occ_2", "occ_3", "occ_4", "occ_5"]]
out_path = config.SUBMISSION_DIR / 'lgbm_ranker_submission.csv'
utils.save_submission(sub, out_path)
print(f"[INFO] Saved submission to {out_path} | shape: {sub.shape}")

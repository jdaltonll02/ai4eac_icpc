import math
import numpy as np
import pandas as pd
from collections import Counter, defaultdict
from lightgbm import LGBMRanker
from common import config, utils, seed, preprocessing, metrics

seed.set_seed(config.SEED)
utils.setup_logging()

SKILL_COLS = [f'skill_{i}' for i in range(1, 6)]
OCC_COLS = [f'occ_{i}' for i in range(1, 6)]
TOP_K_CANDIDATES = 100
DROP_COLS = {"qid", "label", "candidate_occ"}
SKILL_META_COLS = ["SUBCATEGORY_NAME", "CATEGORY_NAME", "TYPE", "IS_SOFTWARE", "IS_LANGUAGE"]


def norm_id(x):
    if pd.isna(x):
        return "unknown"
    s = str(x).strip()
    if s.endswith(".0") and s.replace(".", "", 1).isdigit():
        s = s[:-2]
    return s


def load_and_norm(data_dir, fname):
    df = preprocessing.load_data(data_dir, fname)
    for c in df.columns:
        df[c] = df[c].map(norm_id)
    return df


def fit_label_map(values):
    vals = sorted(set(values))
    return {v: i for i, v in enumerate(vals)}


def build_artifacts(source_df):
    skill_occ = defaultdict(Counter)
    pair_occ = defaultdict(Counter)
    combo_occ = defaultdict(Counter)
    occ_counter = Counter()
    occ_skills = defaultdict(set)
    for row in source_df.itertuples(index=False):
        qskills = sorted({getattr(row, c) for c in SKILL_COLS if getattr(row, c) != "unknown"})
        true_occs = [getattr(row, c) for c in OCC_COLS if getattr(row, c) != "unknown"]
        if not qskills or not true_occs:
            continue
        for occ in true_occs:
            combo_occ[tuple(qskills)][occ] += 1
        for i, s1 in enumerate(qskills):
            for s2 in qskills[i + 1:]:
                for occ in true_occs:
                    pair_occ[(s1, s2)][occ] += 1
        for skill in qskills:
            for occ in true_occs:
                skill_occ[skill][occ] += 1
                occ_counter[occ] += 1
                occ_skills[occ].add(skill)
    total_pairs = max(sum(sum(v.values()) for v in skill_occ.values()), 1)
    skill_df_map = {skill: len(cnts) for skill, cnts in skill_occ.items()}
    skill_weights = {
        skill: math.log((1 + total_pairs) / (1 + df)) + 1.0
        for skill, df in skill_df_map.items()
    }
    occ_prior = {occ: cnt / max(sum(occ_counter.values()), 1) for occ, cnt in occ_counter.items()}
    global_rank = [occ for occ, _ in occ_counter.most_common()]
    return {
        "skill_occ": skill_occ, "pair_occ": pair_occ, "combo_occ": combo_occ,
        "occ_skills": occ_skills, "skill_weights": skill_weights,
        "occ_prior": occ_prior, "global_rank": global_rank,
    }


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


def precompute_occ_skill_meta(artifacts, skill_meta):
    """Precompute per-occupation skill metadata aggregates once."""
    occ_cat = {}   # occ -> Counter of CATEGORY_NAME
    occ_sub = {}   # occ -> Counter of SUBCATEGORY_NAME
    occ_sw = {}    # occ -> int (IS_SOFTWARE count)
    occ_lang = {}  # occ -> int (IS_LANGUAGE count)
    for occ, skill_set in artifacts["occ_skills"].items():
        cats, subs, sw, lang = Counter(), Counter(), 0, 0
        for s in skill_set:
            if s in skill_meta.index:
                cats[str(skill_meta.at[s, "CATEGORY_NAME"])] += 1
                subs[str(skill_meta.at[s, "SUBCATEGORY_NAME"])] += 1
                if str(skill_meta.at[s, "IS_SOFTWARE"]).lower() in ("true", "1"):
                    sw += 1
                if str(skill_meta.at[s, "IS_LANGUAGE"]).lower() in ("true", "1"):
                    lang += 1
        occ_cat[occ] = cats
        occ_sub[occ] = subs
        occ_sw[occ] = sw
        occ_lang[occ] = lang
    return occ_cat, occ_sub, occ_sw, occ_lang


def build_ranker_df(source_df, artifacts, skill_label_map, occ_meta, occ_label_maps, occ_feature_cols, skill_meta, skill_meta_label_maps, occ_cat, occ_sub, occ_sw, occ_lang, start_qid=0, has_labels=True):
    rows = []
    group_sizes = []
    for qid, row in enumerate(source_df.itertuples(index=False), start=start_qid):
        qskills = [str(getattr(row, c)) for c in SKILL_COLS]
        true_set = {str(getattr(row, c)) for c in OCC_COLS if str(getattr(row, c)) != "unknown"} if has_labels else set()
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
        group_start = len(rows)
        for rank_idx, occ in enumerate(candidates, start=1):
            occ_skill_set = artifacts["occ_skills"].get(occ, set())
            overlap_count = len(qskill_set.intersection(occ_skill_set))
            cat_overlap = sum((q_categories & occ_cat.get(occ, Counter())).values())
            subcat_overlap = sum((q_subcategories & occ_sub.get(occ, Counter())).values())
            item = {
                "qid": qid,
                "label": int(occ in true_set),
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
            rows.append(item)
        group_sizes.append(len(rows) - group_start)
    return pd.DataFrame(rows), np.asarray(group_sizes, dtype=np.int32)


def apk(actual, predicted, k=5):
    if not actual:
        return 0.0
    score, hits = 0.0, 0.0
    predicted = predicted[:k]
    for i, occ in enumerate(predicted, start=1):
        if occ in actual and occ not in predicted[:i - 1]:
            hits += 1.0
            score += hits / i
    return score / min(len(actual), k)


# --- Load data ---
print("[INFO] Loading data...")
df_train = load_and_norm(config.RAW_DATA_DIR, 'Train.csv')
df_skills = load_and_norm(config.RAW_DATA_DIR, 'Skills.csv')
df_occupations = load_and_norm(config.RAW_DATA_DIR, 'Occupations.csv')

# --- Build metadata encoders ---
occ_meta = df_occupations.drop_duplicates("ID").set_index("ID")
occ_feature_cols = [c for c in df_occupations.columns if c != "ID"]
for c in occ_feature_cols:
    occ_meta[c] = occ_meta[c].astype(str).fillna("unknown")
occ_label_maps = {c: fit_label_map(occ_meta[c].tolist() + ["unknown"]) for c in occ_feature_cols}

skill_meta = df_skills.drop_duplicates("ID").set_index("ID")
for c in SKILL_META_COLS:
    skill_meta[c] = skill_meta[c].astype(str).fillna("unknown")
skill_meta_label_maps = {c: fit_label_map(skill_meta[c].tolist() + ["unknown"]) for c in SKILL_META_COLS}

all_skill_values = set(pd.unique(df_train[SKILL_COLS].values.ravel()).tolist())
all_skill_values = {str(s) for s in all_skill_values if pd.notna(s)}
all_skill_values.add("unknown")
skill_label_map = fit_label_map(all_skill_values)

# --- Train/val split ---
rng = np.random.default_rng(config.SEED)
all_idx = np.arange(len(df_train))
rng.shuffle(all_idx)
n_val = max(1, int(len(all_idx) * 0.20))
val_idx = all_idx[:n_val]
fit_idx = all_idx[n_val:]
train_fit = df_train.iloc[fit_idx].reset_index(drop=True)
train_val = df_train.iloc[val_idx].reset_index(drop=True)

print(f"[INFO] fit={len(train_fit)} | val={len(train_val)}")

# --- Build features ---
fit_artifacts = build_artifacts(train_fit)
print("[INFO] Precomputing occupation skill metadata...")
fit_occ_cat, fit_occ_sub, fit_occ_sw, fit_occ_lang = precompute_occ_skill_meta(fit_artifacts, skill_meta)
print("[INFO] Building train/val ranker dataframes...")
train_rank_df, group_train = build_ranker_df(train_fit, fit_artifacts, skill_label_map, occ_meta, occ_label_maps, occ_feature_cols, skill_meta, skill_meta_label_maps, fit_occ_cat, fit_occ_sub, fit_occ_sw, fit_occ_lang, start_qid=1)
val_rank_df, group_val = build_ranker_df(train_val, fit_artifacts, skill_label_map, occ_meta, occ_label_maps, occ_feature_cols, skill_meta, skill_meta_label_maps, fit_occ_cat, fit_occ_sub, fit_occ_sw, fit_occ_lang, start_qid=len(train_fit) + 1)

feature_cols = [c for c in train_rank_df.columns if c not in DROP_COLS]
print(f"[INFO] Features: {len(feature_cols)} -> {feature_cols}")

# --- Train ranker ---
ranker = LGBMRanker(
    objective="lambdarank",
    metric="ndcg",
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=20,
    subsample=0.9,
    colsample_bytree=0.9,
    random_state=config.SEED,
    force_row_wise=True,
    verbosity=-1,
)
ranker.fit(train_rank_df[feature_cols], train_rank_df["label"].astype(int), group=group_train)

# --- Validate ---
val_rank_df = val_rank_df.copy()
val_rank_df["pred_score"] = ranker.predict(val_rank_df[feature_cols])
cv_scores = []
for _, g in val_rank_df.groupby("qid", sort=False):
    actual = g.loc[g["label"] == 1, "candidate_occ"].tolist()
    predicted = g.sort_values("pred_score", ascending=False)["candidate_occ"].head(5).tolist()
    cv_scores.append(apk(actual, predicted))
local_map5 = float(np.mean(cv_scores)) if cv_scores else 0.0
print(f"[INFO] Local CV MAP@5: {local_map5:.6f}")

# --- Refit on full data ---
print("[INFO] Refitting on full training data...")
full_artifacts = build_artifacts(df_train)
full_occ_cat, full_occ_sub, full_occ_sw, full_occ_lang = precompute_occ_skill_meta(full_artifacts, skill_meta)
full_rank_df, full_group = build_ranker_df(df_train, full_artifacts, skill_label_map, occ_meta, occ_label_maps, occ_feature_cols, skill_meta, skill_meta_label_maps, full_occ_cat, full_occ_sub, full_occ_sw, full_occ_lang, start_qid=1)
feature_cols = [c for c in full_rank_df.columns if c not in DROP_COLS]
ranker.fit(full_rank_df[feature_cols], full_rank_df["label"].astype(int), group=full_group)

# --- Save ---
utils.save_pickle(ranker, config.PROCESSED_DATA_DIR / 'lgbm_ranker.pkl')
utils.save_pickle(full_artifacts, config.PROCESSED_DATA_DIR / 'lgbm_ranker_artifacts.pkl')
utils.save_pickle({
    "skill_label_map": skill_label_map,
    "occ_meta": occ_meta,
    "occ_label_maps": occ_label_maps,
    "occ_feature_cols": occ_feature_cols,
    "skill_meta": skill_meta,
    "skill_meta_label_maps": skill_meta_label_maps,
    "occ_cat": full_occ_cat,
    "occ_sub": full_occ_sub,
    "occ_sw": full_occ_sw,
    "occ_lang": full_occ_lang,
    "feature_cols": feature_cols,
}, config.PROCESSED_DATA_DIR / 'lgbm_ranker_meta.pkl')
print(f"[INFO] Done. Refit on full data with {len(feature_cols)} features.")

import numpy as np
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity

SKILL_COLS = [f'skill_{i}' for i in range(1, 6)]
OCC_COLS = [f'occ_{i}' for i in range(1, 6)]

def _float_defaultdict():
    return defaultdict(float)

class SBERTMatcher:
    def __init__(self, occ_embeddings, occ_ids):
        self.occ_embeddings = occ_embeddings
        self.occ_ids = np.array(occ_ids)
        self.occ_id_to_idx = {oid: i for i, oid in enumerate(occ_ids)}
        # co-occurrence scores: skill_id -> {occ_id: score}
        self.cooc = defaultdict(_float_defaultdict)

    def fit_cooccurrence(self, df_train):
        """Build skill->occupation co-occurrence counts from training data."""
        occ_count = defaultdict(float)
        for _, row in df_train.iterrows():
            occs = [row[c] for c in OCC_COLS]
            for occ in occs:
                occ_count[occ] += 1
        # Weight by inverse occ frequency so rare but precise matches score higher
        for _, row in df_train.iterrows():
            skills = [row[c] for c in SKILL_COLS]
            occs = [row[c] for c in OCC_COLS]
            for skill in skills:
                for occ in occs:
                    self.cooc[skill][occ] += 1.0 / (occ_count[occ] ** 0.5)

    def predict_topk(self, skill_embeddings, df, k=5, alpha=0.6):
        """Blend cosine similarity with co-occurrence scores.
        alpha: weight for cosine sim (1-alpha for co-occurrence).
        """
        cos_sims = cosine_similarity(skill_embeddings, self.occ_embeddings)  # (N, O)
        n = len(df)
        final_scores = cos_sims.copy()

        if self.cooc:
            cooc_matrix = np.zeros_like(cos_sims)
            for i, (_, row) in enumerate(df.iterrows()):
                skills = [row[c] for c in SKILL_COLS]
                for skill in skills:
                    for occ, score in self.cooc[skill].items():
                        if occ in self.occ_id_to_idx:
                            cooc_matrix[i, self.occ_id_to_idx[occ]] += score
            # Normalize co-occurrence scores per row
            row_max = cooc_matrix.max(axis=1, keepdims=True)
            row_max[row_max == 0] = 1
            cooc_matrix /= row_max
            final_scores = alpha * cos_sims + (1 - alpha) * cooc_matrix

        topk_idx = np.argsort(-final_scores, axis=1)[:, :k]
        return [[self.occ_ids[i] for i in row] for row in topk_idx]

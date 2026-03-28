import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class SBERTMatcher:
    def __init__(self, occ_embeddings, occ_ids):
        self.occ_embeddings = occ_embeddings
        self.occ_ids = occ_ids

    def predict_topk(self, skill_embeddings, k=5):
        sims = cosine_similarity(skill_embeddings, self.occ_embeddings)
        topk_idx = np.argsort(-sims, axis=1)[:, :k]
        return [[self.occ_ids[i] for i in row] for row in topk_idx]

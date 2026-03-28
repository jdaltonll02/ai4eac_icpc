import numpy as np

def mapk(actual, predicted, k=5):
    """
    Computes the mean average precision at k (mAP@k)
    actual: list of lists of true labels
    predicted: list of lists of predicted labels
    """
    def apk(a, p, k):
        if len(p) > k:
            p = p[:k]
        score = 0.0
        num_hits = 0.0
        for i, pred in enumerate(p):
            if pred in a and pred not in p[:i]:
                num_hits += 1.0
                score += num_hits / (i + 1.0)
        return score / min(len(a), k)
    return np.mean([apk(a, p, k) for a, p in zip(actual, predicted)])

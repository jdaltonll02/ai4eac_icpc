import lightgbm as lgb
import numpy as np
import logging

class LightGBMLambdaRanker:
    def __init__(self, params=None):
        self.params = params or {
            'objective': 'lambdarank',
            'metric': 'map',
            'random_state': 42,
            'verbosity': -1,
            'label_gain': [0, 1]
        }
        self.model = None

    def fit(self, X, y, group, early_stopping_rounds=20, eval_set=None):
        lgb_train = lgb.Dataset(X, y, group=group)
        valid_sets = [lgb_train]
        valid_names = ['train']
        if eval_set:
            lgb_eval = lgb.Dataset(eval_set[0], eval_set[1], group=eval_set[2], reference=lgb_train)
            valid_sets.append(lgb_eval)
            valid_names.append('valid')
        self.model = lgb.train(
            self.params,
            lgb_train,
            num_boost_round=1000,
            valid_sets=valid_sets,
            valid_names=valid_names,
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=100
        )

    def predict(self, X, group, top_k=5):
        preds = self.model.predict(X)
        results = []
        idx = 0
        for g in group:
            group_preds = preds[idx:idx+g]
            topk_idx = np.argsort(-group_preds)[:top_k]
            results.append(topk_idx)
            idx += g
        return results

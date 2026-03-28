import lightgbm as lgb
import numpy as np
import logging

class LightGBMClassifier:
    def __init__(self, params=None):
        self.params = params or {
            'objective': 'multiclass',
            'num_class': None,  # to be set
            'metric': 'multi_logloss',
            'random_state': 42,
            'verbosity': -1
        }
        self.model = None

    def fit(self, X, y, num_class, early_stopping_rounds=20, eval_set=None):
        self.params['num_class'] = num_class
        lgb_train = lgb.Dataset(X, y)
        valid_sets = [lgb_train]
        valid_names = ['train']
        callbacks = []
        if eval_set is not None:
            lgb_eval = lgb.Dataset(eval_set[0], eval_set[1], reference=lgb_train)
            valid_sets.append(lgb_eval)
            valid_names.append('valid')
            callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds))
        callbacks.append(lgb.log_evaluation(period=100))
        self.model = lgb.train(
            self.params,
            lgb_train,
            num_boost_round=1000,
            valid_sets=valid_sets,
            valid_names=valid_names,
            callbacks=callbacks
        )

    def predict(self, X, top_k=5):
        proba = self.model.predict(X)
        topk_idx = np.argsort(-proba, axis=1)[:, :top_k]
        return topk_idx

import logging
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

from common import config, utils, seed, preprocessing, metrics
from finetuned_sbert_model.dataset import build_skill_lookup, build_occ_lookup, build_skill_text
from finetuned_sbert_model.model import FinetunedSBERTMatcher

seed.set_seed(config.SEED)
utils.setup_logging()

df_train = preprocessing.load_data(config.RAW_DATA_DIR, 'Train.csv')
occ_df   = preprocessing.load_data(config.RAW_DATA_DIR, 'Occupations.csv')
skill_df = preprocessing.load_data(config.RAW_DATA_DIR, 'Skills.csv')

skill_lookup = build_skill_lookup(skill_df)
occ_lookup   = build_occ_lookup(occ_df)
occ_ids      = occ_df['ID'].tolist()

df_fit, df_val = train_test_split(df_train, test_size=0.1, random_state=config.SEED)
df_fit = df_fit.reset_index(drop=True)
df_val = df_val.reset_index(drop=True)

matcher, cross_encoder, _, _ = utils.load_pickle(
    config.PROCESSED_DATA_DIR / 'crossencoder_matcher.pkl'
)

ft_model_path   = '/data/hf_cache/jgibson2/finetuned_sbert'
checkpoint_path = ft_model_path / 'checkpoint-245'
biencoder = SentenceTransformer('all-mpnet-base-v2')
if checkpoint_path.exists():
    from safetensors.torch import load_file
    state_dict = load_file(str(checkpoint_path / 'model.safetensors'), device='cpu')
    biencoder[0].auto_model.load_state_dict(state_dict, strict=False)

occ_embs = biencoder.encode(
    [occ_lookup[oid] for oid in occ_ids],
    batch_size=64, show_progress_bar=True, convert_to_numpy=True
)
matcher.occ_embeddings = occ_embs

val_texts      = [build_skill_text(row, skill_lookup) for _, row in df_val.iterrows()]
val_embs       = biencoder.encode(val_texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
val_candidates = matcher.predict_topk_candidates(val_embs, df_val, k=20)

y_true = df_val[[f'occ_{i}' for i in range(1, 6)]].values.tolist()

y_pred = []
for i, (_, row) in enumerate(df_val.iterrows()):
    pairs     = [[val_texts[i], occ_lookup.get(c, str(c))] for c in val_candidates[i]]
    ce_scores = cross_encoder.predict(pairs, show_progress_bar=False)
    ranked    = [c for _, c in sorted(zip(ce_scores, val_candidates[i]), reverse=True)]
    y_pred.append(ranked[:5])

score = metrics.mapk(y_true, y_pred, k=5)
logging.info(f'Cross-encoder val mAP@5: {score:.5f}')

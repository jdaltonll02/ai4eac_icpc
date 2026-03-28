import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path
from common import config, utils, seed, preprocessing
from ncf_model.model import NCF

seed.set_seed(config.SEED)
utils.setup_logging()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

df_test = preprocessing.load_data(config.RAW_DATA_DIR, 'Test.csv')
df_skills = preprocessing.load_data(config.RAW_DATA_DIR, 'Skills.csv')
df_occupations = preprocessing.load_data(config.RAW_DATA_DIR, 'Occupations.csv')
skill2idx = utils.load_pickle(config.PROCESSED_DATA_DIR / 'ncf_skill2idx.pkl')
occ2idx = utils.load_pickle(config.PROCESSED_DATA_DIR / 'ncf_occ2idx.pkl')
idx2occ = utils.load_pickle(config.PROCESSED_DATA_DIR / 'ncf_idx2occ.pkl')

model = NCF(len(skill2idx), len(occ2idx))
model.load_state_dict(torch.load(config.PROCESSED_DATA_DIR / 'ncf_model.pt', map_location=device))
model.to(device)
model.eval()

all_occs = list(occ2idx.values())

results = []
for _, row in df_test.iterrows():
    skills = torch.tensor([skill2idx[row[f'skill_{i}']] for i in range(1, 6)], dtype=torch.long).unsqueeze(0).repeat(len(all_occs), 1).to(device)
    occs = torch.tensor(all_occs, dtype=torch.long).to(device)
    with torch.no_grad():
        scores = model(skills, occs)
    topk_idx = torch.topk(scores, 5).indices.cpu().numpy()
    pred_occs = [idx2occ[all_occs[i]] for i in topk_idx]
    results.append(pred_occs)

sub = pd.DataFrame({'ID': df_test['ID']})
for i in range(5):
    sub[f'occ_{i+1}'] = [row[i] for row in results]

utils.save_submission(sub, config.SUBMISSION_DIR / 'ncf_submission.csv')

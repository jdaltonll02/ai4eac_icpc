import pandas as pd
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from common import config, utils, seed, preprocessing, metrics
from ncf_model.dataset import NCFSkillJobDataset
from ncf_model.model import NCF

seed.set_seed(config.SEED)
utils.setup_logging()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load data
df_train = preprocessing.load_data(config.RAW_DATA_DIR, 'Train.csv')
df_skills = preprocessing.load_data(config.RAW_DATA_DIR, 'Skills.csv')
df_occupations = preprocessing.load_data(config.RAW_DATA_DIR, 'Occupations.csv')

skill2idx = {s: i for i, s in enumerate(df_skills['ID'].unique())}
occ2idx = {o: i for i, o in enumerate(df_occupations['ID'].unique())}
idx2occ = {i: o for o, i in occ2idx.items()}

# Dataset and DataLoader
dataset = NCFSkillJobDataset(df_train, skill2idx, occ2idx)
dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

# Model
model = NCF(len(skill2idx), len(occ2idx)).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.BCEWithLogitsLoss()

# Training loop
for epoch in range(5):
    model.train()
    total_loss = 0
    for skills, occ, label in dataloader:
        skills, occ, label = skills.to(device), occ.to(device), label.to(device)
        optimizer.zero_grad()
        output = model(skills, occ)
        loss = criterion(output, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * skills.size(0)
    print(f'Epoch {epoch+1}, Loss: {total_loss/len(dataset):.4f}')

# Save model and mappings
torch.save(model.state_dict(), config.PROCESSED_DATA_DIR / 'ncf_model.pt')
utils.save_pickle(skill2idx, config.PROCESSED_DATA_DIR / 'ncf_skill2idx.pkl')
utils.save_pickle(occ2idx, config.PROCESSED_DATA_DIR / 'ncf_occ2idx.pkl')
utils.save_pickle(idx2occ, config.PROCESSED_DATA_DIR / 'ncf_idx2occ.pkl')

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset

class NCFSkillJobDataset(Dataset):
    def __init__(self, df, skill2idx, occ2idx):
        self.samples = []
        for _, row in df.iterrows():
            skills = [skill2idx[row[f'skill_{i}']] for i in range(1, 6)]
            occs = [occ2idx[row[f'occ_{i}']] for i in range(1, 6)]
            for occ in occs:
                self.samples.append((skills, occ, 1))
            # Negative sampling
            all_occs = set(occ2idx.values())
            neg_occs = list(all_occs - set(occs))
            neg_samples = np.random.choice(neg_occs, size=5, replace=False)
            for occ in neg_samples:
                self.samples.append((skills, occ, 0))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        skills, occ, label = self.samples[idx]
        return torch.tensor(skills, dtype=torch.long), torch.tensor(occ, dtype=torch.long), torch.tensor(label, dtype=torch.float32)

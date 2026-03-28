import torch
import torch.nn as nn
import torch.nn.functional as F

class NCF(nn.Module):
    def __init__(self, n_skills, n_occs, emb_dim=32):
        super().__init__()
        self.skill_emb = nn.Embedding(n_skills, emb_dim)
        self.occ_emb = nn.Embedding(n_occs, emb_dim)
        self.fc1 = nn.Linear(emb_dim * 5 + emb_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
    def forward(self, skills, occ):
        skill_vecs = self.skill_emb(skills)  # (batch, 5, emb_dim)
        skill_vec = skill_vecs.view(skill_vecs.size(0), -1)  # (batch, 5*emb_dim)
        occ_vec = self.occ_emb(occ)  # (batch, emb_dim)
        x = torch.cat([skill_vec, occ_vec], dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x.squeeze(-1)

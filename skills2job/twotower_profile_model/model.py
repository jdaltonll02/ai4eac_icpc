import torch
import torch.nn as nn
import torch.nn.functional as F


class UserTower(nn.Module):
    def __init__(self, n_skills, emb_dim, hidden_dim, output_dim, dropout=0.1,
                 skill_emb_init=None, n_heads=4):
        super().__init__()
        self.skill_emb = nn.Embedding(n_skills, emb_dim, padding_idx=0)
        if skill_emb_init is not None:
            with torch.no_grad():
                self.skill_emb.weight[1:] = skill_emb_init

        # Multi-head self-attention: skills attend to each other
        self.self_attn = nn.MultiheadAttention(emb_dim, num_heads=n_heads,
                                               dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(emb_dim)

        # Separate cross-attention for pooling: learned query attends to skill context
        self.pool_attn = nn.MultiheadAttention(emb_dim, num_heads=n_heads,
                                               dropout=dropout, batch_first=True)
        self.pool_query = nn.Parameter(torch.randn(1, 1, emb_dim))

        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, skill_ids):
        # skill_ids: (B, S)
        B = skill_ids.shape[0]
        x = self.skill_emb(skill_ids)                          # (B, S, D)
        pad_mask = (skill_ids == 0)                            # (B, S) True = ignore

        # Self-attention: skills interact with each other
        x2, _ = self.self_attn(x, x, x, key_padding_mask=pad_mask)
        x = self.attn_norm(x + x2)                            # residual

        # Cross-attention pooling: separate module, learned query attends to all skills
        q = self.pool_query.expand(B, -1, -1)                 # (B, 1, D)
        pooled, _ = self.pool_attn(q, x, x, key_padding_mask=pad_mask)
        x = pooled.squeeze(1)                                  # (B, D)

        return F.normalize(self.net(x), dim=-1)


class JobTower(nn.Module):
    def __init__(self, n_occs, emb_dim, hidden_dim, output_dim, dropout=0.1, occ_emb_init=None):
        super().__init__()
        self.occ_emb = nn.Embedding(n_occs, emb_dim)
        if occ_emb_init is not None:
            with torch.no_grad():
                self.occ_emb.weight.copy_(occ_emb_init)
        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, occ_ids):
        x = self.occ_emb(occ_ids)
        return F.normalize(self.net(x), dim=-1)


class TwoTowerModel(nn.Module):
    def __init__(self, n_skills, n_occs, emb_dim=256, hidden_dim=512, output_dim=256,
                 dropout=0.1, skill_emb_init=None, occ_emb_init=None, n_heads=4):
        super().__init__()
        self.user_tower = UserTower(n_skills, emb_dim, hidden_dim, output_dim,
                                    dropout, skill_emb_init, n_heads)
        self.job_tower = JobTower(n_occs, emb_dim, hidden_dim, output_dim, dropout, occ_emb_init)
        self.temperature = nn.Parameter(torch.ones(1) * 0.07)

    def forward(self, skill_ids, occ_ids):
        u = self.user_tower(skill_ids)
        j = self.job_tower(occ_ids)
        return (u * j).sum(dim=-1) / self.temperature.clamp(min=0.01)

    def get_user_embedding(self, skill_ids):
        return self.user_tower(skill_ids)

    def get_job_embedding(self, occ_ids):
        return self.job_tower(occ_ids)

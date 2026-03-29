
import torch
import torch.nn as nn
import torch.nn.functional as F

def get_activation(name):
    if name == 'relu':
        return nn.ReLU()
    elif name == 'gelu':
        return nn.GELU()
    elif name == 'tanh':
        return nn.Tanh()
    elif name == 'leakyrelu':
        return nn.LeakyReLU()
    else:
        raise ValueError(f"Unsupported activation: {name}")

def make_mlp(input_dim, hidden_dim, output_dim, depth, dropout, activation, batchnorm):
    layers = []
    for i in range(depth):
        in_dim = input_dim if i == 0 else hidden_dim
        layers.append(nn.Linear(in_dim, hidden_dim))
        if batchnorm:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(get_activation(activation))
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden_dim, output_dim))
    return nn.Sequential(*layers)

class TwoTowerModel(nn.Module):
    def __init__(self, num_skills, num_skill_per_user, num_jobs, 
                 num_skill_cats, num_skill_subcats, num_skill_types,
                 num_job_groups, num_job_careers, emb_dim=256, dropout=0.2,
                 mlp_depth=2, mlp_hidden=256, activation='relu', batchnorm=False):
        super().__init__()
        # Embedding for each skill ID
        self.skill_emb = nn.Embedding(num_skills, emb_dim)
        self.skill_cat_emb = nn.Embedding(num_skill_cats, 16)
        self.skill_subcat_emb = nn.Embedding(num_skill_subcats, 16)
        self.skill_type_emb = nn.Embedding(num_skill_types, 8)
        self.num_skill_per_user = num_skill_per_user
        # Embedding for each occupation/job ID
        self.job_emb = nn.Embedding(num_jobs, emb_dim)
        self.job_group_emb = nn.Embedding(num_job_groups, 16)
        self.job_career_emb = nn.Embedding(num_job_careers, 16)

        # Configurable MLPs for each tower
        self.skill_mlp = make_mlp(
            input_dim=emb_dim + 16 + 16 + 8,
            hidden_dim=mlp_hidden,
            output_dim=emb_dim,
            depth=mlp_depth,
            dropout=dropout,
            activation=activation,
            batchnorm=batchnorm
        )
        self.job_mlp = make_mlp(
            input_dim=emb_dim + 16 + 16,
            hidden_dim=mlp_hidden,
            output_dim=emb_dim,
            depth=mlp_depth,
            dropout=dropout,
            activation=activation,
            batchnorm=batchnorm
        )

    def forward(self, skill_ids, job_ids, skill_cat_ids=None, skill_subcat_ids=None, skill_type_ids=None, job_group_ids=None, job_career_ids=None):
        # skill_ids: (batch, num_skill_per_user)
        # job_ids: (batch,) or (num_jobs,)
        # skill_cat_ids, skill_subcat_ids, skill_type_ids: (batch, num_skill_per_user)
        # job_group_ids, job_career_ids: (batch,) or (num_jobs,)

        # User tower: mean pool skill embeddings and metadata
        skill_vecs = self.skill_emb(skill_ids)  # (batch, num_skill_per_user, emb_dim)
        if skill_cat_ids is not None and skill_subcat_ids is not None and skill_type_ids is not None:
            cat_vecs = self.skill_cat_emb(skill_cat_ids)
            subcat_vecs = self.skill_subcat_emb(skill_subcat_ids)
            type_vecs = self.skill_type_emb(skill_type_ids)
            skill_vecs = torch.cat([skill_vecs, cat_vecs, subcat_vecs, type_vecs], dim=-1)
        skill_emb = skill_vecs.mean(dim=1)      # (batch, emb_dim+metadata)
        skill_emb = self.skill_mlp(skill_emb)

        # Job tower: embedding lookup and metadata
        job_vecs = self.job_emb(job_ids)
        if job_group_ids is not None and job_career_ids is not None:
            group_vecs = self.job_group_emb(job_group_ids)
            career_vecs = self.job_career_emb(job_career_ids)
            job_vecs = torch.cat([job_vecs, group_vecs, career_vecs], dim=-1)
        job_emb = self.job_mlp(job_vecs)

        # Normalize for cosine similarity
        skill_emb = F.normalize(skill_emb, dim=-1)
        job_emb = F.normalize(job_emb, dim=-1)
        return skill_emb, job_emb

    def score(self, skill_ids, job_ids, skill_cat_ids=None, skill_subcat_ids=None, skill_type_ids=None, job_group_ids=None, job_career_ids=None):
        skill_emb, job_emb = self.forward(skill_ids, job_ids, skill_cat_ids, skill_subcat_ids, skill_type_ids, job_group_ids, job_career_ids)
        return (skill_emb * job_emb).sum(dim=-1)

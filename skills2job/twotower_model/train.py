
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import yaml

from .model import TwoTowerModel
from common.metrics import mapk
from common import config, seed

SKILL_COLS = [f'skill_{i}' for i in range(1, 6)]
OCC_COLS = [f'occ_{i}' for i in range(1, 6)]

class JobSkillMetaDataset(Dataset):
    def __init__(self, skill_id_arr, job_id_arr, labels, skill_cat_arr, skill_subcat_arr, skill_type_arr, job_group_arr, job_career_arr):
        self.skill_id_arr = skill_id_arr
        self.job_id_arr = job_id_arr
        self.labels = labels
        self.skill_cat_arr = skill_cat_arr
        self.skill_subcat_arr = skill_subcat_arr
        self.skill_type_arr = skill_type_arr
        self.job_group_arr = job_group_arr
        self.job_career_arr = job_career_arr
    def __len__(self):
        return len(self.labels)
    def __getitem__(self, idx):
        return (
            torch.tensor(self.skill_id_arr[idx], dtype=torch.long),
            torch.tensor(self.job_id_arr[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            torch.tensor(self.skill_cat_arr[idx], dtype=torch.long),
            torch.tensor(self.skill_subcat_arr[idx], dtype=torch.long),
            torch.tensor(self.skill_type_arr[idx], dtype=torch.long),
            torch.tensor(self.job_group_arr[idx], dtype=torch.long),
            torch.tensor(self.job_career_arr[idx], dtype=torch.long)
        )

def build_id_maps(train_df, skills_df, occs_df):
    all_skill_ids = pd.unique(pd.Series(skills_df['ID'].tolist() + [sid for row in train_df[SKILL_COLS].values for sid in row]))
    skill2idx = {sid: i for i, sid in enumerate(all_skill_ids)}
    all_occ_ids = pd.unique(pd.Series(occs_df['ID'].tolist() + [oid for row in train_df[OCC_COLS].values for oid in row]))
    occ2idx = {oid: i for i, oid in enumerate(all_occ_ids)}
    cat2idx = {cat: i for i, cat in enumerate(pd.unique(skills_df['CATEGORY_NAME']))}
    subcat2idx = {subcat: i for i, subcat in enumerate(pd.unique(skills_df['SUBCATEGORY_NAME']))}
    type2idx = {typ: i for i, typ in enumerate(pd.unique(skills_df['TYPE']))}
    group2idx = {grp: i for i, grp in enumerate(pd.unique(occs_df['OCCUPATION_GROUP_NAME']))}
    career2idx = {car: i for i, car in enumerate(pd.unique(occs_df['CAREER_AREA_NAME']))}
    return skill2idx, occ2idx, cat2idx, subcat2idx, type2idx, group2idx, career2idx

def create_training_samples(train_df, skill2idx, occ2idx, num_neg=5):
    skill_id_arr, job_id_arr, labels = [], [], []
    occ_id_list = list(occ2idx.keys())
    for _, row in train_df.iterrows():
        skill_ids = [skill2idx[sid] for sid in row[SKILL_COLS]]
        for occ in row[OCC_COLS]:
            job_id = occ2idx[occ]
            skill_id_arr.append(skill_ids)
            job_id_arr.append(job_id)
            labels.append(1.0)
        true_occs = set(row[OCC_COLS])
        neg_candidates = [oid for oid in occ_id_list if oid not in true_occs]
        if len(neg_candidates) >= num_neg*len(row[OCC_COLS]):
            neg_samples = np.random.choice(neg_candidates, size=num_neg*len(row[OCC_COLS]), replace=False)
        else:
            neg_samples = np.random.choice(neg_candidates, size=num_neg*len(row[OCC_COLS]), replace=True)
        for occ in neg_samples:
            job_id = occ2idx[occ]
            skill_id_arr.append(skill_ids)
            job_id_arr.append(job_id)
            labels.append(0.0)
    return np.array(skill_id_arr), np.array(job_id_arr), np.array(labels)

def train():
    # Select device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    # Load hyperparameters from config.yml
    config_path = Path(__file__).parent / 'config.yml'
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    seed.set_seed(cfg.get('seed', 42))

    # Load data
    train_df = pd.read_csv(config.RAW_DATA_DIR / 'Train.csv')
    skills_df = pd.read_csv(config.RAW_DATA_DIR / 'Skills.csv')
    occs_df = pd.read_csv(config.RAW_DATA_DIR / 'Occupations.csv')

    # Split train/val
    val_frac = cfg.get('val_frac', 0.1)
    train_split = train_df.sample(frac=1-cfg.get('val_frac', 0.1), random_state=cfg.get('seed', 42))
    val_split = train_df.drop(train_split.index)

    skill2idx, occ2idx, cat2idx, subcat2idx, type2idx, group2idx, career2idx = build_id_maps(train_df, skills_df, occs_df)
    num_skills = len(skill2idx)
    num_jobs = len(occ2idx)
    num_skill_per_user = 5
    num_skill_cats = len(cat2idx)
    num_skill_subcats = len(subcat2idx)
    num_skill_types = len(type2idx)
    num_job_groups = len(group2idx)
    num_job_careers = len(career2idx)

    skill_meta = skills_df.set_index('ID')[['CATEGORY_NAME', 'SUBCATEGORY_NAME', 'TYPE']].to_dict('index')
    occ_meta = occs_df.set_index('ID')[['OCCUPATION_GROUP_NAME', 'CAREER_AREA_NAME']].to_dict('index')

    num_neg = cfg.get('num_negatives', 2)
    skill_id_arr, job_id_arr, labels = create_training_samples(
        train_split, skill2idx, occ2idx, num_neg=num_neg
    )
    val_skill_id_arr, val_job_id_arr, val_labels = create_training_samples(
        val_split, skill2idx, occ2idx, num_neg=num_neg
    )


    def build_meta(skill_id_arr, job_id_arr):
        skill_cat_arr, skill_subcat_arr, skill_type_arr, job_group_arr, job_career_arr = [], [], [], [], []
        for skill_ids, job_id in zip(skill_id_arr, job_id_arr):
            cats, subcats, types = [], [], []
            for idx in skill_ids:
                sid = list(skill2idx.keys())[list(skill2idx.values()).index(idx)]
                meta = skill_meta.get(sid, {'CATEGORY_NAME': list(cat2idx.keys())[0], 'SUBCATEGORY_NAME': list(subcat2idx.keys())[0], 'TYPE': list(type2idx.keys())[0]})
                cats.append(cat2idx[meta['CATEGORY_NAME']])
                subcats.append(subcat2idx[meta['SUBCATEGORY_NAME']])
                types.append(type2idx[meta['TYPE']])
            skill_cat_arr.append(cats)
            skill_subcat_arr.append(subcats)
            skill_type_arr.append(types)
            oid = list(occ2idx.keys())[list(occ2idx.values()).index(job_id)]
            meta = occ_meta.get(oid, {'OCCUPATION_GROUP_NAME': list(group2idx.keys())[0], 'CAREER_AREA_NAME': list(career2idx.keys())[0]})
            job_group_arr.append(group2idx[meta['OCCUPATION_GROUP_NAME']])
            job_career_arr.append(career2idx[meta['CAREER_AREA_NAME']])
        return skill_cat_arr, skill_subcat_arr, skill_type_arr, job_group_arr, job_career_arr

    skill_cat_arr, skill_subcat_arr, skill_type_arr, job_group_arr, job_career_arr = build_meta(skill_id_arr, job_id_arr)
    val_skill_cat_arr, val_skill_subcat_arr, val_skill_type_arr, val_job_group_arr, val_job_career_arr = build_meta(val_skill_id_arr, val_job_id_arr)

    dataset = JobSkillMetaDataset(skill_id_arr, job_id_arr, labels, skill_cat_arr, skill_subcat_arr, skill_type_arr, job_group_arr, job_career_arr)
    loader = DataLoader(dataset, batch_size=cfg.get('batch_size', 128), shuffle=True)
    val_dataset = JobSkillMetaDataset(val_skill_id_arr, val_job_id_arr, val_labels, val_skill_cat_arr, val_skill_subcat_arr, val_skill_type_arr, val_job_group_arr, val_job_career_arr)
    val_loader = DataLoader(val_dataset, batch_size=cfg.get('batch_size', 128), shuffle=False)

    model = TwoTowerModel(
        num_skills=num_skills, num_skill_per_user=num_skill_per_user, num_jobs=num_jobs,
        num_skill_cats=num_skill_cats, num_skill_subcats=num_skill_subcats, num_skill_types=num_skill_types,
        num_job_groups=num_job_groups, num_job_careers=num_job_careers,
        emb_dim=cfg.get('embedding_dim', 256),
        dropout=cfg.get('dropout', 0.2),
        mlp_depth=cfg.get('mlp_depth', 2),
        mlp_hidden=cfg.get('mlp_hidden', 256),
        activation=cfg.get('activation', 'relu'),
        batchnorm=cfg.get('batchnorm', False)
    ).to(device)

    # Optimizer selection
    optimizer_name = cfg.get('optimizer', 'adam').lower()
    weight_decay = cfg.get('weight_decay', 0.0)
    lr = cfg.get('learning_rate', 1e-3)
    if optimizer_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    # Scheduler (optional)
    scheduler = None
    if 'scheduler' in cfg and cfg['scheduler']:
        sched_cfg = cfg['scheduler']
        if sched_cfg.get('type', '').lower() == 'steplr':
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=sched_cfg.get('step_size', 10), gamma=sched_cfg.get('gamma', 0.1))
        # Add more schedulers as needed

    criterion = nn.BCEWithLogitsLoss()


    best_val_loss = float('inf')
    best_state = None
    patience = cfg.get('early_stopping_patience', 20)
    epochs_no_improve = 0
    model.train()
    for epoch in range(cfg.get('epochs', 30)):
        total_loss = 0
        for skill_ids, job_ids, label, skill_cats, skill_subcats, skill_types, job_groups, job_careers in loader:
            # Move tensors to device
            skill_ids = skill_ids.to(device)
            job_ids = job_ids.to(device)
            label = label.to(device)
            skill_cats = skill_cats.to(device)
            skill_subcats = skill_subcats.to(device)
            skill_types = skill_types.to(device)
            job_groups = job_groups.to(device)
            job_careers = job_careers.to(device)

            optimizer.zero_grad()
            score = model.score(skill_ids, job_ids, skill_cats, skill_subcats, skill_types, job_groups, job_careers)
            loss = criterion(score, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * skill_ids.size(0)
        if scheduler is not None:
            scheduler.step()
        train_loss = total_loss / len(dataset)

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for skill_ids, job_ids, label, skill_cats, skill_subcats, skill_types, job_groups, job_careers in val_loader:
                skill_ids = skill_ids.to(device)
                job_ids = job_ids.to(device)
                label = label.to(device)
                skill_cats = skill_cats.to(device)
                skill_subcats = skill_subcats.to(device)
                skill_types = skill_types.to(device)
                job_groups = job_groups.to(device)
                job_careers = job_careers.to(device)
                score = model.score(skill_ids, job_ids, skill_cats, skill_subcats, skill_types, job_groups, job_careers)
                loss = criterion(score, label)
                val_loss += loss.item() * skill_ids.size(0)
        val_loss = val_loss / len(val_dataset)
        print(f"Epoch {epoch+1}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        model.train()

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        # Early stopping
        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1}. Best Val Loss: {best_val_loss:.4f}")
            break


    torch.save(model.state_dict(), 'twotower_model.pt')
    if best_state is not None:
        torch.save(best_state, 'twotower_model_best.pt')
    import pickle
    with open('twotower_skill2idx.pkl', 'wb') as f:
        pickle.dump(skill2idx, f)
    with open('twotower_occ2idx.pkl', 'wb') as f:
        pickle.dump(occ2idx, f)
    with open('twotower_cat2idx.pkl', 'wb') as f:
        pickle.dump(cat2idx, f)
    with open('twotower_subcat2idx.pkl', 'wb') as f:
        pickle.dump(subcat2idx, f)
    with open('twotower_type2idx.pkl', 'wb') as f:
        pickle.dump(type2idx, f)
    with open('twotower_group2idx.pkl', 'wb') as f:
        pickle.dump(group2idx, f)
    with open('twotower_career2idx.pkl', 'wb') as f:
        pickle.dump(career2idx, f)

    # --- MAP@5 Evaluation ---
    def compute_map(loader, dataset, desc):
        model.eval()
        all_true, all_pred = [], []
        with torch.no_grad():
            for skill_ids, job_ids, label, skill_cats, skill_subcats, skill_types, job_groups, job_careers in loader:
                skill_ids = skill_ids.to(device)
                skill_cats = skill_cats.to(device)
                skill_subcats = skill_subcats.to(device)
                skill_types = skill_types.to(device)
                job_groups = job_groups.to(device)
                job_careers = job_careers.to(device)
                # For each sample, score against all jobs
                for i in range(skill_ids.size(0)):
                    s_ids = skill_ids[i].unsqueeze(0)
                    s_cats = skill_cats[i].unsqueeze(0)
                    s_subcats = skill_subcats[i].unsqueeze(0)
                    s_types = skill_types[i].unsqueeze(0)
                    s_groups = job_groups[i].unsqueeze(0)
                    s_careers = job_careers[i].unsqueeze(0)
                    # Score against all jobs
                    all_job_ids = torch.arange(num_jobs, device=device)
                    all_group_ids = torch.zeros_like(all_job_ids)
                    all_career_ids = torch.zeros_like(all_job_ids)
                    job_embs = model.job_emb(all_job_ids)
                    group_embs = model.job_group_emb(all_group_ids)
                    career_embs = model.job_career_emb(all_career_ids)
                    job_vecs = torch.cat([job_embs, group_embs, career_embs], dim=-1)
                    job_vecs = model.job_mlp(job_vecs)
                    job_vecs = nn.functional.normalize(job_vecs, dim=-1)
                    skill_emb, _ = model.forward(s_ids, all_job_ids[:1], s_cats, s_subcats, s_types, s_groups, s_careers)
                    skill_emb = skill_emb.squeeze(0)
                    scores = (skill_emb * job_vecs).sum(dim=-1)
                    topk = torch.topk(scores, 5).indices.cpu().numpy().tolist()
                    true_job = [job_ids[i].item()]
                    all_true.append(true_job)
                    all_pred.append(topk)
        map5 = mapk(all_true, all_pred, k=5)
        print(f"{desc} MAP@5: {map5:.4f}")
        return map5

    print("Evaluating MAP@5 on training set...")
    compute_map(loader, dataset, desc="Train")
    print("Evaluating MAP@5 on validation set...")
    compute_map(val_loader, val_dataset, desc="Validation")

if __name__ == '__main__':
    train()
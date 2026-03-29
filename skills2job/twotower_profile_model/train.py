import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import joblib
import yaml
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from tqdm import tqdm

from model import TwoTowerModel


# ---------------------------------------------------------------------------
# Metric
# ---------------------------------------------------------------------------

def mapk(true_list, pred_list, k=5):
    score = 0.0
    for t, p in zip(true_list, pred_list):
        hits, avg_prec = 0, 0.0
        for i, pred in enumerate(p[:k]):
            if pred in t:
                hits += 1
                avg_prec += hits / (i + 1)
        avg_prec /= min(len(t), k)
        score += avg_prec
    return score / len(true_list)


# ---------------------------------------------------------------------------
# Text-based embedding initialisation
# ---------------------------------------------------------------------------

def build_tfidf_embeddings(df, skills_csv, occs_csv, skill2idx, occ2idx, emb_dim):
    """
    Build TF-IDF vectors for every skill and occupation, then project to emb_dim
    via truncated SVD so the embeddings carry semantic meaning from the start.
    Returns skill_emb_init (n_skills-1, emb_dim) and occ_emb_init (n_occs, emb_dim).
    """
    from sklearn.decomposition import TruncatedSVD

    skills_df = pd.read_csv(skills_csv)
    occs_df = pd.read_csv(occs_csv)

    def skill_text(row):
        parts = [str(row['NAME']), str(row['SUBCATEGORY_NAME']), str(row['CATEGORY_NAME'])]
        if pd.notna(row.get('DESCRIPTION', '')):
            parts.append(str(row['DESCRIPTION'])[:300])
        return ' '.join(parts)

    def occ_text(row):
        parts = [str(row['OCCUPATION_NAME']), str(row['OCCUPATION_GROUP_NAME']),
                 str(row['CAREER_AREA_NAME'])]
        if pd.notna(row.get('OCCUPATION_DESCRIPTION', '')):
            parts.append(str(row['OCCUPATION_DESCRIPTION'])[:300])
        return ' '.join(parts)

    skill_id_to_text = {str(r['ID']): skill_text(r) for _, r in skills_df.iterrows()}
    occ_id_to_text = {str(int(r['ID'])): occ_text(r) for _, r in occs_df.iterrows()}

    n_skills_vocab = len(skill2idx)
    n_occs_vocab = len(occ2idx)

    skill_texts_ordered = [''] * n_skills_vocab
    for skill_id, idx in skill2idx.items():
        skill_texts_ordered[idx - 1] = skill_id_to_text.get(str(skill_id), str(skill_id))

    occ_texts_ordered = [''] * n_occs_vocab
    for occ_id, idx in occ2idx.items():
        occ_texts_ordered[idx] = occ_id_to_text.get(str(occ_id), str(occ_id))

    all_texts = skill_texts_ordered + occ_texts_ordered
    tfidf = TfidfVectorizer(max_features=min(4096, emb_dim * 8), ngram_range=(1, 2),
                            sublinear_tf=True, min_df=1)
    X = tfidf.fit_transform(all_texts)

    svd = TruncatedSVD(n_components=emb_dim, random_state=42)
    X_reduced = svd.fit_transform(X)
    X_reduced = normalize(X_reduced, norm='l2')

    skill_emb_init = torch.FloatTensor(X_reduced[:n_skills_vocab])
    occ_emb_init = torch.FloatTensor(X_reduced[n_skills_vocab:])

    # --- Unseen skill mapping ---
    # For skills in Skills.csv but NOT in train vocab, find their nearest
    # neighbour in TF-IDF space and store the mapping for inference.
    skill_tfidf_vecs = X[:n_skills_vocab]  # sparse (n_train_skills, vocab)
    all_skills_in_csv = [str(r['ID']) for _, r in skills_df.iterrows()]
    unseen = [s for s in all_skills_in_csv if s not in skill2idx]
    unseen_texts = [skill_id_to_text[s] for s in unseen]
    unseen_to_idx = {}
    if unseen_texts:
        X_unseen = tfidf.transform(unseen_texts)
        X_unseen_reduced = normalize(svd.transform(X_unseen), norm='l2')
        # cosine similarity: unseen x train_skills
        sims = X_unseen_reduced @ X_reduced[:n_skills_vocab].T
        nn_indices = sims.argmax(axis=1)  # nearest train skill index (0-based)
        for s, nn_idx in zip(unseen, nn_indices):
            # map unseen skill ID -> nearest known skill2idx (1-based)
            nn_skill = skill_texts_ordered[nn_idx]  # text, not needed
            # find skill_id with this index
            unseen_to_idx[s] = int(nn_idx) + 1  # +1 because skill2idx is 1-based

    print(f"TF-IDF SVD embeddings: skill={skill_emb_init.shape}, occ={occ_emb_init.shape}, "
          f"explained_var={svd.explained_variance_ratio_.sum():.3f}")
    print(f"Unseen skills mapped to nearest neighbour: {len(unseen_to_idx)}")
    return skill_emb_init, occ_emb_init, unseen_to_idx


# ---------------------------------------------------------------------------
# Vocab + metadata
# ---------------------------------------------------------------------------

def build_vocab(df):
    skill_cols = [c for c in df.columns if c.startswith('skill_')]
    occ_cols = [c for c in df.columns if c.startswith('occ_')]
    all_skills = sorted(pd.unique(df[skill_cols].values.ravel()).tolist())
    all_occs = sorted(pd.unique(df[occ_cols].values.ravel()).astype(str).tolist())
    skill2idx = {s: i + 1 for i, s in enumerate(all_skills)}   # 0 = padding
    occ2idx = {o: i for i, o in enumerate(all_occs)}
    idx2occ = {i: o for o, i in occ2idx.items()}
    return skill2idx, occ2idx, idx2occ, skill_cols, occ_cols


def prepare_features(df, artifacts_dir, skills_csv, occs_csv, emb_dim):
    print("\nFEATURE ENGINEERING\n" + "=" * 40)
    skill2idx, occ2idx, idx2occ, skill_cols, occ_cols = build_vocab(df)
    n_skills = len(skill2idx) + 1
    n_occs = len(occ2idx)

    skill_emb_init, occ_emb_init, unseen_to_idx = build_tfidf_embeddings(
        df, skills_csv, occs_csv, skill2idx, occ2idx, emb_dim)

    metadata = {
        'skill2idx': skill2idx,
        'occ2idx': occ2idx,
        'idx2occ': idx2occ,
        'n_skills': n_skills,
        'n_occs': n_occs,
        'skill_cols': skill_cols,
        'occ_cols': occ_cols,
        'skill_emb_init': skill_emb_init,
        'occ_emb_init': occ_emb_init,
        'unseen_to_idx': unseen_to_idx,
    }
    os.makedirs(artifacts_dir, exist_ok=True)
    joblib.dump(metadata, os.path.join(artifacts_dir, 'feature_metadata.pkl'))
    print(f"Vocab: {n_skills} skills, {n_occs} occupations")
    print(f"Saved feature metadata to {artifacts_dir}/feature_metadata.pkl")
    return metadata


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class SkillsJobDataset(Dataset):
    def __init__(self, df, skill2idx, occ2idx, skill_cols, occ_cols):
        self.skill_rows, self.occ_rows = [], []
        for _, row in df.iterrows():
            self.skill_rows.append([skill2idx.get(str(s), 0) for s in row[skill_cols]])
            self.occ_rows.append([occ2idx[str(o)] for o in row[occ_cols]])

    def __len__(self):
        return len(self.skill_rows)

    def __getitem__(self, idx):
        return (torch.LongTensor(self.skill_rows[idx]),
                torch.LongTensor(self.occ_rows[idx]))


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def infonce_loss(user_embs, job_embs, temperature):
    """In-batch InfoNCE: diagonal of (B,B) score matrix is the positive."""
    logits = torch.mm(user_embs, job_embs.T) / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return nn.functional.cross_entropy(logits, labels)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, device, all_job_embs_detached, hard_neg_weight):
    model.train()
    total_loss = 0.0
    n_occs = all_job_embs_detached.shape[0]

    for skill_ids, pos_occ_ids in tqdm(loader, desc='Training', leave=False):
        skill_ids = skill_ids.to(device)
        pos_occ_ids = pos_occ_ids.to(device)
        optimizer.zero_grad()

        u = model.get_user_embedding(skill_ids)   # (B, D)
        loss = 0.0

        for k in range(pos_occ_ids.shape[1]):
            pos_ids = pos_occ_ids[:, k]
            j_pos = model.get_job_embedding(pos_ids)

            # In-batch InfoNCE
            loss += infonce_loss(u, j_pos, model.temperature.clamp(min=0.01))

            # Hard negatives: mine top-scoring wrong jobs from full occ set
            if hard_neg_weight > 0 and all_job_embs_detached is not None:
                with torch.no_grad():
                    scores = torch.mm(u.detach(), all_job_embs_detached.T)  # (B, n_occs)
                    # Zero out true positives so they can't be selected as negatives
                    for ki in range(pos_occ_ids.shape[1]):
                        scores.scatter_(1, pos_occ_ids[:, ki].unsqueeze(1), -1e9)
                    hard_neg_ids = scores.argmax(dim=1)  # (B,)
                j_hard = model.get_job_embedding(hard_neg_ids)
                pos_score = (u * j_pos).sum(dim=1) / model.temperature.clamp(min=0.01)
                neg_score = (u * j_hard).sum(dim=1) / model.temperature.clamp(min=0.01)
                hard_loss = torch.clamp(neg_score - pos_score + 1.0, min=0).mean()
                loss += hard_neg_weight * hard_loss

        loss = loss / pos_occ_ids.shape[1]
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def get_all_job_embs(model, n_occs, device, batch_size=256):
    model.eval()
    embs = []
    for start in range(0, n_occs, batch_size):
        ids = torch.arange(start, min(start + batch_size, n_occs), device=device)
        embs.append(model.get_job_embedding(ids))
    return torch.cat(embs, dim=0)


@torch.no_grad()
def evaluate(model, val_df, skill2idx, occ2idx, idx2occ, skill_cols, occ_cols, device):
    model.eval()
    all_job_embs = get_all_job_embs(model, len(occ2idx), device)
    preds_list, trues_list = [], []
    for _, row in val_df.iterrows():
        skill_ids = torch.LongTensor([[skill2idx.get(str(s), 0) for s in row[skill_cols]]]).to(device)
        u = model.get_user_embedding(skill_ids)
        sims = (u * all_job_embs).sum(dim=1)
        topk = torch.topk(sims, k=5).indices.cpu().numpy()
        preds_list.append([idx2occ[i] for i in topk])
        trues_list.append([str(o) for o in row[occ_cols]])
    return mapk(trues_list, preds_list)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_model(metadata, config):
    return TwoTowerModel(
        n_skills=metadata['n_skills'],
        n_occs=metadata['n_occs'],
        emb_dim=config['emb_dim'],
        hidden_dim=config['hidden_dim'],
        output_dim=config['output_dim'],
        dropout=config['dropout'],
        skill_emb_init=metadata['skill_emb_init'],
        occ_emb_init=metadata['occ_emb_init'],
        n_heads=config.get('n_heads', 4),
    )


def run_training(tr_df, val_df, metadata, config, model_path, device):
    skill2idx = metadata['skill2idx']
    occ2idx = metadata['occ2idx']
    idx2occ = metadata['idx2occ']
    skill_cols = metadata['skill_cols']
    occ_cols = metadata['occ_cols']

    tr_dataset = SkillsJobDataset(tr_df, skill2idx, occ2idx, skill_cols, occ_cols)
    tr_loader = DataLoader(tr_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)

    model = build_model(metadata, config).to(device)
    print(model)

    optimizer = optim.AdamW(model.parameters(), lr=config['learning_rate'],
                            weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])

    best_val_map = 0.0
    patience_counter = 0
    hard_neg_weight = config.get('hard_neg_weight', 0.5)

    for epoch in range(1, config['epochs'] + 1):
        # Refresh hard-negative job embeddings every epoch
        all_job_embs = get_all_job_embs(model, metadata['n_occs'], device).detach()

        train_loss = train_epoch(model, tr_loader, optimizer, device,
                                 all_job_embs, hard_neg_weight)
        scheduler.step()

        if val_df is not None:
            val_map = evaluate(model, val_df, skill2idx, occ2idx, idx2occ,
                               skill_cols, occ_cols, device)
            print(f"Epoch {epoch}/{config['epochs']} - Train Loss: {train_loss:.4f} | Val MAP@5: {val_map:.4f}")

            if val_map > best_val_map:
                best_val_map = val_map
                patience_counter = 0
                torch.save(model.state_dict(), model_path)
            else:
                patience_counter += 1
                if patience_counter >= config['early_stopping_patience']:
                    print(f"Early stopping at epoch {epoch}. Best Val MAP@5: {best_val_map:.4f}")
                    break
        else:
            print(f"Epoch {epoch}/{config['epochs']} - Train Loss: {train_loss:.4f}")
            torch.save(model.state_dict(), model_path)

    print(f"Saved best model to {model_path}")
    return best_val_map


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--output-dir', type=str, default='models')
    parser.add_argument('--config', type=str, default='config.yml')
    parser.add_argument('--full', action='store_true',
                        help='Train on full dataset (no val split) for final submission')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    df = pd.read_csv(args.data)
    skills_csv = config.get('skills_data', '../data/raw/Skills.csv')
    occs_csv = config.get('occupations_data', '../data/raw/Occupations.csv')

    metadata = prepare_features(df, args.output_dir, skills_csv, occs_csv, config['emb_dim'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_path = os.path.join(args.output_dir, 'twotower_profile_model.pt')

    if args.full:
        print("\nTraining on FULL dataset (no validation split)")
        run_training(df, None, metadata, config, model_path, device)
    else:
        tr_df, val_df = train_test_split(df, test_size=0.2, random_state=config['seed'])
        run_training(tr_df, val_df, metadata, config, model_path, device)


if __name__ == '__main__':
    main()

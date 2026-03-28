import torch
import numpy as np
import pandas as pd
from .model import TwoTowerModel
from common import config, utils
import pickle

SKILL_COLS = [f'skill_{i}' for i in range(1, 6)]


    # Load mappings and model
    with open('twotower_skill2idx.pkl', 'rb') as f:
        skill2idx = pickle.load(f)
    with open('twotower_occ2idx.pkl', 'rb') as f:
        occ2idx = pickle.load(f)
    with open('twotower_cat2idx.pkl', 'rb') as f:
        cat2idx = pickle.load(f)
    with open('twotower_subcat2idx.pkl', 'rb') as f:
        subcat2idx = pickle.load(f)
    with open('twotower_type2idx.pkl', 'rb') as f:
        type2idx = pickle.load(f)
    with open('twotower_group2idx.pkl', 'rb') as f:
        group2idx = pickle.load(f)
    with open('twotower_career2idx.pkl', 'rb') as f:
        career2idx = pickle.load(f)
    idx2occ = {v: k for k, v in occ2idx.items()}
    num_skills = len(skill2idx)
    num_jobs = len(occ2idx)
    num_skill_per_user = 5
    num_skill_cats = len(cat2idx)
    num_skill_subcats = len(subcat2idx)
    num_skill_types = len(type2idx)
    num_job_groups = len(group2idx)
    num_job_careers = len(career2idx)

    model = TwoTowerModel(
        num_skills=num_skills, num_skill_per_user=num_skill_per_user, num_jobs=num_jobs,
        num_skill_cats=num_skill_cats, num_skill_subcats=num_skill_subcats, num_skill_types=num_skill_types,
        num_job_groups=num_job_groups, num_job_careers=num_job_careers, emb_dim=256, dropout=0.2)
    model.load_state_dict(torch.load('twotower_model.pt', map_location='cpu'))
    model.eval()

    # Load test data and metadata
    test_df = pd.read_csv(config.RAW_DATA_DIR / 'Test.csv')
    skills_df = pd.read_csv(config.RAW_DATA_DIR / 'Skills.csv')
    occs_df = pd.read_csv(config.RAW_DATA_DIR / 'Occupations.csv')
    skill_meta = skills_df.set_index('ID')[['CATEGORY_NAME', 'SUBCATEGORY_NAME', 'TYPE']].to_dict('index')
    occ_meta = occs_df.set_index('ID')[['OCCUPATION_GROUP_NAME', 'CAREER_AREA_NAME']].to_dict('index')

    # Prepare skill and metadata arrays for test set
    skill_id_arr = []
    skill_cat_arr = []
    skill_subcat_arr = []
    skill_type_arr = []
    for _, row in test_df.iterrows():
        skill_ids = [skill2idx.get(sid, 0) for sid in row[SKILL_COLS]]
        cats, subcats, types = [], [], []
        for sid in row[SKILL_COLS]:
            meta = skill_meta.get(sid, {'CATEGORY_NAME': list(cat2idx.keys())[0], 'SUBCATEGORY_NAME': list(subcat2idx.keys())[0], 'TYPE': list(type2idx.keys())[0]})
            cats.append(cat2idx[meta['CATEGORY_NAME']])
            subcats.append(subcat2idx[meta['SUBCATEGORY_NAME']])
            types.append(type2idx[meta['TYPE']])
        skill_id_arr.append(skill_ids)
        skill_cat_arr.append(cats)
        skill_subcat_arr.append(subcats)
        skill_type_arr.append(types)

    # Prepare all job ids and metadata for scoring
    all_job_ids = np.arange(num_jobs)
    job_group_arr = []
    job_career_arr = []
    for oid in [idx2occ[j] for j in all_job_ids]:
        meta = occ_meta.get(oid, {'OCCUPATION_GROUP_NAME': list(group2idx.keys())[0], 'CAREER_AREA_NAME': list(career2idx.keys())[0]})
        job_group_arr.append(group2idx[meta['OCCUPATION_GROUP_NAME']])
        job_career_arr.append(career2idx[meta['CAREER_AREA_NAME']])
    job_group_tensor = torch.tensor(job_group_arr, dtype=torch.long)
    job_career_tensor = torch.tensor(job_career_arr, dtype=torch.long)

    with torch.no_grad():
        # Compute all job embeddings once
        job_embs = model.job_emb(torch.tensor(all_job_ids, dtype=torch.long))
        group_embs = model.job_group_emb(job_group_tensor)
        career_embs = model.job_career_emb(job_career_tensor)
        job_vecs = torch.cat([job_embs, group_embs, career_embs], dim=-1)
        job_embs = model.job_mlp(job_vecs)
        job_embs = job_embs / job_embs.norm(dim=-1, keepdim=True)
        preds = []
        for skill_ids, skill_cats, skill_subcats, skill_types in zip(skill_id_arr, skill_cat_arr, skill_subcat_arr, skill_type_arr):
            skill_ids_tensor = torch.tensor(skill_ids, dtype=torch.long).unsqueeze(0)  # (1, 5)
            skill_cats_tensor = torch.tensor(skill_cats, dtype=torch.long).unsqueeze(0)
            skill_subcats_tensor = torch.tensor(skill_subcats, dtype=torch.long).unsqueeze(0)
            skill_types_tensor = torch.tensor(skill_types, dtype=torch.long).unsqueeze(0)
            # User tower
            skill_vecs = model.skill_emb(skill_ids_tensor)
            cat_vecs = model.skill_cat_emb(skill_cats_tensor)
            subcat_vecs = model.skill_subcat_emb(skill_subcats_tensor)
            type_vecs = model.skill_type_emb(skill_types_tensor)
            skill_vecs = torch.cat([skill_vecs, cat_vecs, subcat_vecs, type_vecs], dim=-1)
            skill_emb = skill_vecs.mean(dim=1)
            skill_emb = model.skill_mlp(skill_emb)
            skill_emb = skill_emb / skill_emb.norm(dim=-1, keepdim=True)
            # Compute scores for all jobs
            scores = (skill_emb @ job_embs.T).squeeze(0)
            topk = torch.topk(scores, k=5)
            top5_job_idxs = topk.indices.cpu().numpy()
            top5_job_ids = [idx2occ[j] for j in top5_job_idxs]
            preds.append(top5_job_ids)

    # Build submission DataFrame
    sub = pd.DataFrame({'ID': test_df['ID']})
    for i in range(5):
        sub[f'occ_{i+1}'] = [row[i] for row in preds]
    utils.save_submission(sub, config.SUBMISSION_DIR / 'twotower_submission.csv')
    print(f'Saved submission to {config.SUBMISSION_DIR / 'twotower_submission.csv'} | shape: {sub.shape}')

if __name__ == '__main__':
    main()

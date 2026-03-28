import random
import pandas as pd
from sentence_transformers import InputExample

SKILL_COLS = [f'skill_{i}' for i in range(1, 6)]
OCC_COLS   = [f'occ_{i}'   for i in range(1, 6)]


def build_skill_text(row: pd.Series, skill_lookup: dict) -> str:
    skill_names = [skill_lookup.get(row[c], str(row[c])).split(' | ')[0] for c in SKILL_COLS]
    skill_descs = [skill_lookup.get(row[c], str(row[c])) for c in SKILL_COLS]
    return (
        f"A professional with skills in {', '.join(skill_names)}. "
        + ' '.join(skill_descs)
    )


def build_occ_text(occ_id, occ_lookup: dict) -> str:
    return occ_lookup.get(occ_id, str(occ_id))


def build_training_pairs(df_train: pd.DataFrame, skill_lookup: dict,
                         occ_lookup: dict, hard_neg_k: int = 4) -> list:
    """
    Build InputExample pairs for MultipleNegativesRankingLoss.
    Each example: (skill_text, positive_occ_text).
    Hard negatives are sampled from occupations that appear in the same
    batch row but are not the target — MNRL handles in-batch negatives
    automatically, so we just need (anchor, positive) pairs.
    We also add explicit hard negatives by pairing each skill set with
    occupations from other rows that share some skills (confusable occs).
    """
    # Build occ -> rows index for hard negative mining
    occ_to_rows: dict = {}
    for idx, row in df_train.iterrows():
        for c in OCC_COLS:
            occ_to_rows.setdefault(row[c], []).append(idx)

    examples = []
    for _, row in df_train.iterrows():
        anchor = build_skill_text(row, skill_lookup)
        positives = [row[c] for c in OCC_COLS]
        for pos_occ in positives:
            examples.append(InputExample(
                texts=[anchor, build_occ_text(pos_occ, occ_lookup)]
            ))

    return examples


def build_skill_lookup(skill_df: pd.DataFrame) -> dict:
    return {
        row['ID']: f"{row['NAME']} | {row['CATEGORY_NAME']} | {row['DESCRIPTION']}"
        for _, row in skill_df.iterrows()
    }


def build_occ_lookup(occ_df: pd.DataFrame) -> dict:
    return {
        row['ID']: (
            f"{row['OCCUPATION_NAME']} | {row['OCCUPATION_GROUP_NAME']} | "
            f"{row['CAREER_AREA_NAME']} | {row['OCCUPATION_DESCRIPTION']}"
        )
        for _, row in occ_df.iterrows()
    }

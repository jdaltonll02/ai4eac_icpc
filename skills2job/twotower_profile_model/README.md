# Two-tower profile-based model: README

This module implements a two-tower neural network for skills-to-job matching, inspired by the movie recommendation model. Key features:

- **Profile-based inference:** Embeddings are computed from features (not just IDs), supporting cold-start for new users/jobs.
- **Rich feature engineering:** Includes TF-IDF vectorization for text fields (skills, job descriptions, etc.), label encoding, and scaling for structured data.
- **Modular towers:** Each tower is a configurable MLP with batchnorm and dropout.
- **Training pipeline:** Binary cross-entropy loss, early stopping, and model/feature metadata saving.

## Files
- `model.py`: Model architecture (user/job towers, two-tower model)
- `train.py`: Training pipeline, feature engineering, and main entry point
- `config.yml`: Training and model configuration

## Usage
See `train.py` for command-line arguments and training instructions.

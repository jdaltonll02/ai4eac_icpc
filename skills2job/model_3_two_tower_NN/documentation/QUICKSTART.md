# Two-Tower NN - Quick Start Guide

## 🚀 Get Started in 5 Minutes

### Prerequisites
- ✅ Python 3.13 (or 3.11+)
- ✅ `data/merged_data.csv` exists

### Step 1: Activate Environment

```bash
cd experiments/model_3_two_tower_NN

# Already created for you!
venv\Scripts\activate
```

### Step 2: Train the Model

```bash
# Quick training (10 epochs for testing)
python training.py --epochs 10

# Full training (20 epochs, default)
python training.py
```

**Output:** `models/two_tower_model.pt`

### Step 3: Test Inference

```bash
# With a user profile
python inference_with_profile.py --age 25 --gender M --occupation student --top-k 10

# With a user ID (fetches from API)
python inference_service.py --mode csv --user-id 79185 --top-k 10
```

---

## 📋 Complete Pipeline

Run everything in one command:

```bash
python run_pipeline.py --full
```

This will:
1. ✅ Fetch user profiles from API
2. ✅ Train Two-Tower model
3. ✅ Test inference with sample users

---

## 🔧 Common Commands

### Training Variants

```bash
# Fast training (fewer epochs)
python training.py --epochs 5 --batch-size 512

# High quality (more epochs, smaller batches)
python training.py --epochs 30 --batch-size 128

# Larger embeddings (more capacity)
python training.py --embedding-dim 128
```

### Inference Variants

```bash
# CSV mode (testing with API)
python inference_service.py --mode csv --user-id 79185

# Redis mode (production - when ready)
python inference_service.py --mode redis --user-id 79185

# Batch recommendations
python inference_service.py --mode csv --user-ids 79185,12345,67890
```

### Data Fetching

```bash
# Fetch single user
python fetch_user_data.py --user-id 79185

# Fetch all users
python fetch_user_data.py
```

---

## 📊 Expected Output

### Training
```
======================================================================
TWO-TOWER NEURAL NETWORK TRAINING
======================================================================

Loading data from data/merged_data.csv...
✓ Loaded 50000 interactions

======================================================================
FEATURE ENGINEERING
======================================================================

Processing user features...
Processing movie features...
Found 19 unique genres: ['Action', 'Adventure', ...]

✓ Saved feature metadata to models/feature_metadata.pkl

======================================================================
MODEL ARCHITECTURE
======================================================================

User Tower:
  Input: 3 → Hidden: [128, 64] → Embedding: 64

Movie Tower:
  Input: 19 → Hidden: [128, 64] → Embedding: 64

Total parameters: 42,368

======================================================================
TRAINING
======================================================================

Epoch 1/20 - Train Loss: 0.6842, Val Loss: 0.6735
Epoch 2/20 - Train Loss: 0.6543, Val Loss: 0.6498
...
Epoch 20/20 - Train Loss: 0.5234, Val Loss: 0.5412

✓ Saved model to models/two_tower_model.pt
✓ Saved training history to models/training_history.pkl

======================================================================
TRAINING COMPLETE
======================================================================
```

### Inference
```
======================================================================
USER PROFILE
======================================================================
  age                 : 25
  gender              : M
  occupation          : student

======================================================================
LOADING MODEL
======================================================================
✓ Loaded Two-Tower model from models
  User feature dim: 3
  Movie feature dim: 19

Loading movies catalog...
✓ Loaded 3952 movies

======================================================================
GENERATING RECOMMENDATIONS
======================================================================

Top 10 recommendations:
Rank   Movie ID   Score    Title
----------------------------------------------------------------------
1      1287       0.8754   Star Wars: Episode IV - A New Hope (1977)
2      593        0.8621   The Matrix (1999)
3      1204       0.8543   Inception (2010)
4      260        0.8421   Back to the Future (1985)
5      780        0.8398   Raiders of the Lost Ark (1981)
...

======================================================================
```

---

## 🐛 Troubleshooting

### "ModuleNotFoundError: No module named 'torch'"
```bash
venv\Scripts\activate
pip install -r requirements.txt
```

### "FileNotFoundError: data/merged_data.csv"
Copy training data:
```bash
cp ../path/to/merged_data.csv data/
```

### Training is slow
Use fewer epochs for testing:
```bash
python training.py --epochs 5
```

### Redis connection failed
Use CSV mode for testing:
```bash
python inference_service.py --mode csv --user-id 79185
```

---

## 📚 Next Steps

1. ✅ **Trained model?** → Test inference with different users
2. ✅ **Good results?** → Integrate with software team's Kafka-Redis pipeline
3. ✅ **Ready for production?** → Switch to `--mode redis`

**Full documentation:** See [README.md](README.md) for architecture, mathematics, and detailed usage.

---

**Status:** ✅ Dependencies installed, ready to train!

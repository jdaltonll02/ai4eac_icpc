# Two-Tower Neural Network for Movie Recommendations

**Profile-Based Dynamic Inference for Cold-Start Problem**

## Overview

This model implements a **Two-Tower Neural Network** architecture for movie recommendations, designed to work seamlessly with a Kafka-Redis-based production pipeline. The key innovation is **profile-based dynamic inference**: user embeddings are computed on-the-fly from user profiles (age, gender, occupation), eliminating the need for pre-computed user IDs and solving the cold-start problem.

---

## Architecture

### Two-Tower Design

The model consists of two independent neural networks (towers) that learn embeddings in a shared latent space:

```
┌─────────────────────────────────────────────────────────────────┐
│                      TWO-TOWER ARCHITECTURE                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  User Profile              Movie Features                       │
│  ┌──────────────┐          ┌──────────────┐                    │
│  │ age          │          │ genre_1      │                    │
│  │ gender       │          │ genre_2      │                    │
│  │ occupation   │          │ ...          │                    │
│  └──────────────┘          └──────────────┘                    │
│         │                         │                             │
│         ▼                         ▼                             │
│  ┌──────────────┐          ┌──────────────┐                    │
│  │ User Tower   │          │ Movie Tower  │                    │
│  │ ┌─────────┐  │          │ ┌─────────┐  │                    │
│  │ │ Dense   │  │          │ │ Dense   │  │                    │
│  │ │ 128     │  │          │ │ 128     │  │                    │
│  │ │ ReLU    │  │          │ │ ReLU    │  │                    │
│  │ └─────────┘  │          │ └─────────┘  │                    │
│  │ ┌─────────┐  │          │ ┌─────────┐  │                    │
│  │ │ Dense   │  │          │ │ Dense   │  │                    │
│  │ │ 64      │  │          │ │ 64      │  │                    │
│  │ │ ReLU    │  │          │ │ ReLU    │  │                    │
│  │ └─────────┘  │          │ └─────────┘  │                    │
│  │ ┌─────────┐  │          │ ┌─────────┐  │                    │
│  │ │ Dense   │  │          │ │ Dense   │  │                    │
│  │ │ 64      │  │          │ │ 64      │  │                    │
│  │ │ (emb)   │  │          │ │ (emb)   │  │                    │
│  │ └─────────┘  │          │ └─────────┘  │                    │
│  └──────────────┘          └──────────────┘                    │
│         │                         │                             │
│         └────────┬────────────────┘                             │
│                  ▼                                               │
│         ┌──────────────────┐                                    │
│         │ Dot Product      │                                    │
│         │ score = u^T m    │                                    │
│         └──────────────────┘                                    │
│                  │                                               │
│                  ▼                                               │
│         ┌──────────────────┐                                    │
│         │ Sigmoid          │                                    │
│         │ P(interaction)   │                                    │
│         └──────────────────┘                                    │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Key Components

1. **User Tower**
   - **Input**: User profile features (3 dimensions)
     - Age (scaled): Continuous value normalized to [0, 1]
     - Gender (encoded): Binary 0/1
     - Occupation (encoded): Integer category 0-20
   - **Architecture**: 
     - Dense(3 → 128) + ReLU + BatchNorm + Dropout(0.2)
     - Dense(128 → 64) + ReLU + BatchNorm + Dropout(0.2)
     - Dense(64 → 64) [Embedding Layer]
   - **Output**: 64-dimensional user embedding

2. **Movie Tower**
   - **Input**: Movie genre features (one-hot encoded, ~19 dimensions)
   - **Architecture**:
     - Dense(19 → 128) + ReLU + BatchNorm + Dropout(0.2)
     - Dense(128 → 64) + ReLU + BatchNorm + Dropout(0.2)
     - Dense(64 → 64) [Embedding Layer]
   - **Output**: 64-dimensional movie embedding

3. **Similarity & Prediction**
   - **Dot Product**: `score = sum(user_emb * movie_emb)`
   - **Sigmoid**: `P(interaction) = sigmoid(score)`
   - **Loss**: Binary Cross-Entropy

---

## Mathematics

### Forward Pass

Given:
- User profile: $(age, gender, occupation)$
- Movie features: $(g_1, g_2, ..., g_{19})$ (genre one-hot)

**Step 1: Encode User Profile**
$$
\begin{align}
age_{scaled} &= \frac{age - \mu_{age}}{\sigma_{age}} \\
gender_{enc} &= \begin{cases} 0 & \text{if Female} \\ 1 & \text{if Male} \end{cases} \\
occupation_{enc} &= \text{LabelEncoder}(occupation) \in [0, 20]
\end{align}
$$

**Step 2: User Embedding**
$$
\begin{align}
h_1^{user} &= \text{ReLU}(W_1^{user} \cdot [age_{scaled}, gender_{enc}, occupation_{enc}] + b_1^{user}) \\
h_2^{user} &= \text{ReLU}(W_2^{user} \cdot h_1^{user} + b_2^{user}) \\
\mathbf{u} &= W_3^{user} \cdot h_2^{user} + b_3^{user} \quad \in \mathbb{R}^{64}
\end{align}
$$

**Step 3: Movie Embedding**
$$
\begin{align}
h_1^{movie} &= \text{ReLU}(W_1^{movie} \cdot \mathbf{g} + b_1^{movie}) \\
h_2^{movie} &= \text{ReLU}(W_2^{movie} \cdot h_1^{movie} + b_2^{movie}) \\
\mathbf{m} &= W_3^{movie} \cdot h_2^{movie} + b_3^{movie} \quad \in \mathbb{R}^{64}
\end{align}
$$

**Step 4: Similarity & Prediction**
$$
\begin{align}
\text{score} &= \mathbf{u}^T \mathbf{m} = \sum_{i=1}^{64} u_i \cdot m_i \\
\hat{y} &= \sigma(\text{score}) = \frac{1}{1 + e^{-\text{score}}}
\end{align}
$$

### Training Loss

$$
\mathcal{L} = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]
$$

Where:
- $y_i \in \{0, 1\}$: Binary label (1 if rating ≥ 4, else 0)
- $\hat{y}_i$: Predicted probability
- $N$: Batch size

### Optimization

- **Optimizer**: Adam
- **Learning Rate**: 0.001
- **Weight Decay**: 1e-5 (L2 regularization)
- **Batch Size**: 256
- **Early Stopping**: Patience = 3 epochs

---

## Inference Flow

### Production Flow (Kafka → Redis → Inference)

```
┌────────────────────────────────────────────────────────────────┐
│                     PRODUCTION INFERENCE FLOW                   │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Kafka Message                                              │
│     ┌─────────────────────────────────────┐                   │
│     │ {                                    │                   │
│     │   "user_id": "79185",               │                   │
│     │   "timestamp": "2026-02-13T...",    │                   │
│     │   "request_type": "recommendations" │                   │
│     │ }                                    │                   │
│     └─────────────────────────────────────┘                   │
│                    │                                            │
│                    ▼                                            │
│  2. Software Team's Pipeline                                   │
│     ┌─────────────────────────────────────┐                   │
│     │ Extract user_id                     │                   │
│     │ Fetch profile from database/API     │                   │
│     │ Store in Redis                      │                   │
│     │   Key: user:profile:79185           │                   │
│     │   Value: {age, gender, occupation}  │                   │
│     └─────────────────────────────────────┘                   │
│                    │                                            │
│                    ▼                                            │
│  3. ML Inference Service (inference_service.py --mode redis)  │
│     ┌─────────────────────────────────────┐                   │
│     │ Query Redis for user:profile:79185  │                   │
│     │ profile = {age:25, gender:'M', ...} │                   │
│     └─────────────────────────────────────┘                   │
│                    │                                            │
│                    ▼                                            │
│  4. Compute User Embedding (inference_with_profile.py)        │
│     ┌─────────────────────────────────────┐                   │
│     │ Encode profile to features          │                   │
│     │ user_emb = UserTower(features)      │                   │
│     └─────────────────────────────────────┘                   │
│                    │                                            │
│                    ▼                                            │
│  5. Generate Recommendations                                   │
│     ┌─────────────────────────────────────┐                   │
│     │ Compute movie embeddings (all)      │                   │
│     │ scores = dot(user_emb, movie_embs)  │                   │
│     │ top_k = argsort(scores)[:10]        │                   │
│     └─────────────────────────────────────┘                   │
│                    │                                            │
│                    ▼                                            │
│  6. Response                                                   │
│     ┌─────────────────────────────────────┐                   │
│     │ [                                    │                   │
│     │   {movie_id: 123, title: "...",     │                   │
│     │    score: 0.87},                    │                   │
│     │   ...                                │                   │
│     │ ]                                    │                   │
│     └─────────────────────────────────────┘                   │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

### Testing Flow (CSV Mode)

For testing before Redis is ready:

```
┌────────────────────────────────────────────────────────────────┐
│                      TESTING INFERENCE FLOW                     │
├────────────────────────────────────────────────────────────────┤
│                                                                 │
│  1. Test Request                                               │
│     python inference_service.py --mode csv --user-id 79185    │
│                    │                                            │
│                    ▼                                            │
│  2. Fetch Profile from API (fetch_user_data.py)               │
│     ┌─────────────────────────────────────┐                   │
│     │ Query http://128.2.220.241:8080/user│                   │
│     │ GET /user/79185                      │                   │
│     │ Response: {age, gender, occupation}  │                   │
│     └─────────────────────────────────────┘                   │
│                    │                                            │
│                    ▼                                            │
│  3. Compute User Embedding & Recommend                         │
│     [Same as production steps 4-6]                             │
│                                                                 │
└────────────────────────────────────────────────────────────────┘
```

---

## Setup Instructions

### 1. Create Virtual Environment

```bash
cd experiments/model_3_two_tower_NN
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

**Dependencies:**
- `torch>=2.0.0` - PyTorch for neural networks
- `pandas>=2.2.0` - Data processing
- `numpy>=1.26.0` - Numerical operations
- `scikit-learn>=1.3.0` - Feature encoding & preprocessing
- `requests>=2.31.0` - API calls for profile fetching
- `redis>=5.0.0` - Redis client for production
- `joblib>=1.3.0` - Model serialization
- `tqdm>=4.66.0` - Progress bars

### 3. Prepare Data

Ensure `data/merged_data.csv` exists with columns:
- `userid` - User ID
- `movieid` - Movie ID
- `title` - Movie title
- `genres` - Pipe-separated genres (e.g., "Action|Adventure")
- `age` - User age
- `gender` - User gender ('M'/'F')
- `occupation` - User occupation string
- `rating` - Rating (1-5, optional)

---

## Usage

### Training

#### Full Pipeline (Recommended)

```bash
# Run complete pipeline: fetch profiles, train, test
python run_pipeline.py --full
```

#### Train Only

```bash
# Train with default settings (20 epochs, batch=256)
python training.py

# Custom settings
python training.py --epochs 30 --batch-size 512 --embedding-dim 128
```

**Training Output:**
- `models/two_tower_model.pt` - Trained model weights
- `models/feature_metadata.pkl` - Encoders & scalers
- `models/training_history.pkl` - Loss curves

### Inference

#### Testing Mode (CSV - uses API)

```bash
# Single user by ID
python inference_service.py --mode csv --user-id 79185 --top-k 10

# Single user by profile
python inference_with_profile.py --age 25 --gender M --occupation student --top-k 10

# Batch users
python inference_service.py --mode csv --user-ids 79185,12345,67890 --top-k 5
```

#### Production Mode (Redis)

```bash
# When software team has populated Redis
python inference_service.py --mode redis --user-id 79185 --top-k 10
```

### Profile Fetching (Testing)

```bash
# Fetch single user for testing
python fetch_user_data.py --user-id 79185

# Batch fetch all users from merged_data.csv
python fetch_user_data.py --batch-size 200 --delay 1

# Output: data/preprocessed/users.csv
```

---

## File Structure

```
model_3_two_tower_NN/
├── README.md                    # This file
├── SYSTEM_ARCHITECTURE.md       # Detailed architecture docs (to be created)
├── requirements.txt             # Python dependencies
├── venv/                        # Virtual environment
│
├── data/
│   ├── merged_data.csv          # Training data (userid, movieid, age, gender, occupation, genres, rating)
│   └── preprocessed/
│       └── users.csv            # Fetched user profiles (optional)
│
├── models/                      # Trained models & artifacts
│   ├── two_tower_model.pt       # PyTorch model weights
│   ├── feature_metadata.pkl     # Encoders, scalers, genre list
│   └── training_history.pkl     # Training loss curves
│
├── training.py                  # Train Two-Tower model
├── inference_with_profile.py    # Profile-based inference engine
├── inference_service.py         # Orchestrator (CSV/Redis modes)
├── fetch_user_data.py          # Fetch profiles from API (testing)
├── redis_client.py             # Redis profile fetcher (production)
├── run_pipeline.py             # End-to-end automation
│
└── [Future: monitoring, evaluation scripts]
```

---

## Key Features

### 1. **Profile-Based Inference**
- Computes user embeddings dynamically from profiles
- No need for pre-trained user embeddings
- Solves cold-start problem for new users

### 2. **Dual-Mode Architecture**
- **CSV Mode**: Testing with API-fetched profiles
- **Redis Mode**: Production with software team's pipeline

### 3. **Scalable Training**
- Batch processing with DataLoader
- GPU support (add `--device cuda`)
- Early stopping to prevent overfitting

### 4. **Watched Movie Filtering**
- Excludes already-watched movies from recommendations
- Fetches watch history from Redis (production) or ignores (testing)

---

## Performance Optimization

### Inference Speed

**Pre-compute movie embeddings:**
```python
# Compute once, cache for all users
movie_embeddings = model.get_movie_embedding(all_movie_features)

# For each user request:
user_embedding = model.get_user_embedding(user_profile)
scores = dot(user_embedding, movie_embeddings)
```

**Approximate Nearest Neighbors (ANN):**
For large catalogs (>10K movies), use FAISS or Annoy for fast retrieval:
```python
import faiss
index = faiss.IndexFlatIP(embedding_dim)
index.add(movie_embeddings)
distances, indices = index.search(user_embedding, top_k)
```

### Training Speed

- **GPU**: Add `--device cuda` (5-10x faster)
- **Mixed Precision**: Use `torch.cuda.amp` for 2x speedup
- **Larger Batches**: Increase batch size to 512-1024 if GPU memory allows

---

## Integration with Software Team

### Expected Redis Schema

**User Profile:**
```
Key: user:profile:{user_id}
Value: JSON
{
  "age": 25,
  "gender": "M",
  "occupation": "student"
}
```

**Watched Movies:**
```
Key: user:profile:{user_id}:watched
Value: SET [123, 456, 789, ...]
```

### API Endpoint (Testing)

```
GET http://128.2.220.241:8080/user/{user_id}
Response: {age, gender, occupation}

GET http://128.2.220.241:8080/user/{id1,id2,...,id200}
Response: [{age, gender, occupation}, ...]
```

---

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'torch'"
**Solution:** Activate virtual environment and install dependencies:
```bash
venv\Scripts\activate
pip install -r requirements.txt
```

### Issue: "FileNotFoundError: data/merged_data.csv"
**Solution:** Ensure training data exists:
```bash
ls data/merged_data.csv
# If missing, copy from main project or fetch
```

### Issue: "Redis connection failed"
**Solution:** Redis is optional for testing. Use CSV mode:
```bash
python inference_service.py --mode csv --user-id 79185
```

### Issue: Training is slow
**Solution:**
1. Reduce batch size: `--batch-size 128`
2. Reduce epochs: `--epochs 10`
3. Use GPU if available: `--device cuda`

---

## Next Steps

1. **Evaluate Model**: Create `evaluation.py` to compute metrics (Precision@K, NDCG@K, AUC)
2. **Hyperparameter Tuning**: Experiment with embedding dimensions, hidden layers, learning rates
3. **Feature Engineering**: Add movie features (year, director, actors) and user features (location, preferences)
4. **Production Deployment**: Integrate with software team's Kafka-Redis pipeline
5. **Monitoring**: Add logging, latency tracking, prediction quality metrics

---

## Contact

For questions about this model, contact the ML team or refer to:
- `SYSTEM_ARCHITECTURE.md` - Detailed architecture
- `training.py` - Training implementation
- `inference_with_profile.py` - Inference implementation

---

**Model Version:** 1.0  
**Last Updated:** February 13, 2026  
**Status:** ✅ Ready for testing with CSV mode, awaiting Redis integration for production

"""
Two-Tower Neural Network for Movie Recommendations

Architecture:
- User Tower: Encodes user features (age, gender, occupation, likes, dislikes) → user embedding
- Movie Tower: Encodes movie features (genre, year, etc.) → movie embedding
- Training: Learn embeddings that maximize similarity for positive interactions
- Loss: Binary cross-entropy on user-movie interaction pairs

Mathematics:
- User embedding: u = UserTower(age, gender, occupation, likes_tfidf, dislikes_tfidf)  # R^d
- Movie embedding: m = MovieTower(genre, year, ...)        # R^d
- Similarity: score = dot(u, m) = u^T m
- Prediction: P(interaction) = sigmoid(score)
- Loss: BCE(y_true, P(interaction))

Profile-Based Inference:
- During inference, user embedding is computed dynamically from profile
- Includes TF-IDF features from user's likes/dislikes text
- No need for pre-computed user IDs
- Solves cold-start problem for new users
"""

import os
import argparse
from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from tqdm import tqdm


class MovieInteractionDataset(Dataset):
    """Dataset for user-movie interactions with profile-based features"""
    
    def __init__(
        self,
        user_features: np.ndarray,
        movie_features: np.ndarray,
        labels: np.ndarray
    ):
        self.user_features = torch.FloatTensor(user_features)
        self.movie_features = torch.FloatTensor(movie_features)
        self.labels = torch.FloatTensor(labels)
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        return {
            'user_features': self.user_features[idx],
            'movie_features': self.movie_features[idx],
            'label': self.labels[idx]
        }


class UserTower(nn.Module):
    """User tower: encodes user profile → user embedding"""
    
    def __init__(self, input_dim: int, hidden_dims: list, embedding_dim: int, dropout: float = 0.2):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Final embedding layer (no activation - allow negative values)
        layers.append(nn.Linear(prev_dim, embedding_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class MovieTower(nn.Module):
    """Movie tower: encodes movie features → movie embedding"""
    
    def __init__(self, input_dim: int, hidden_dims: list, embedding_dim: int, dropout: float = 0.2):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_dim),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Final embedding layer (no activation - allow negative values)
        layers.append(nn.Linear(prev_dim, embedding_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class TwoTowerModel(nn.Module):
    """
    Two-Tower Neural Network for Recommendations
    
    Computes dot product similarity between user and movie embeddings,
    then applies sigmoid for binary classification.
    """
    
    def __init__(
        self,
        user_input_dim: int,
        movie_input_dim: int,
        embedding_dim: int = 64,
        user_hidden_dims: list = [128, 64],
        movie_hidden_dims: list = [128, 64],
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.user_tower = UserTower(user_input_dim, user_hidden_dims, embedding_dim, dropout)
        self.movie_tower = MovieTower(movie_input_dim, movie_hidden_dims, embedding_dim, dropout)
    
    def forward(self, user_features, movie_features):
        """
        Forward pass: compute user and movie embeddings, then dot product
        
        Args:
            user_features: [batch_size, user_input_dim]
            movie_features: [batch_size, movie_input_dim]
        
        Returns:
            scores: [batch_size] - sigmoid probabilities
        """
        user_emb = self.user_tower(user_features)  # [batch_size, embedding_dim]
        movie_emb = self.movie_tower(movie_features)  # [batch_size, embedding_dim]
        
        # Dot product: sum(user_emb * movie_emb, dim=1)
        scores = torch.sum(user_emb * movie_emb, dim=1)  # [batch_size]
        
        # Sigmoid for probability
        return torch.sigmoid(scores)
    
    def get_user_embedding(self, user_features):
        """Get user embedding (for inference)"""
        return self.user_tower(user_features)
    
    def get_movie_embedding(self, movie_features):
        """Get movie embedding (for inference)"""
        return self.movie_tower(movie_features)


class TwoTowerTrainer:
    """Trainer for Two-Tower model with profile-based features"""
    
    def __init__(
        self,
        model: TwoTowerModel,
        device: str = 'cpu',
        learning_rate: float = 0.001,
        weight_decay: float = 1e-5
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.criterion = nn.BCELoss()
        self.history = {'train_loss': [], 'val_loss': []}
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        for batch in tqdm(train_loader, desc='Training'):
            user_features = batch['user_features'].to(self.device)
            movie_features = batch['movie_features'].to(self.device)
            labels = batch['label'].to(self.device)
            
            self.optimizer.zero_grad()
            predictions = self.model(user_features, movie_features)
            loss = self.criterion(predictions, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader: DataLoader) -> float:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                user_features = batch['user_features'].to(self.device)
                movie_features = batch['movie_features'].to(self.device)
                labels = batch['label'].to(self.device)
                
                predictions = self.model(user_features, movie_features)
                loss = self.criterion(predictions, labels)
                
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 10
        # early_stopping_patience: int = 3
    ):
        """Train the model with early stopping"""
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Early stopping
            # if val_loss < best_val_loss:
            #     best_val_loss = val_loss
            #     patience_counter = 0
            # else:
            #     patience_counter += 1
            #     if patience_counter >= early_stopping_patience:
            #         print(f"Early stopping triggered at epoch {epoch+1}")
            #         break


def prepare_features(df: pd.DataFrame, artifacts_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Prepare user and movie features for Two-Tower model
    
    Returns:
        user_features: [n_samples, user_feature_dim]
        movie_features: [n_samples, movie_feature_dim]
        labels: [n_samples]
        metadata: Dict with encoders, scalers, feature dims
    """
    print("\n" + "="*70)
    print("FEATURE ENGINEERING")
    print("="*70)
    
    # User features: age, gender, occupation, likes, dislikes
    print("\nProcessing user features...")
    user_df = df[['age', 'gender', 'occupation']].copy()
    
    # Encode gender
    gender_encoder = LabelEncoder()
    user_df['gender_encoded'] = gender_encoder.fit_transform(user_df['gender'])
    
    # Encode occupation
    occupation_encoder = LabelEncoder()
    user_df['occupation_encoded'] = occupation_encoder.fit_transform(user_df['occupation'])
    
    # Scale age
    age_scaler = StandardScaler()
    user_df['age_scaled'] = age_scaler.fit_transform(user_df[['age']])
    
    # Extract text features from self_description_likes and self_description_dislikes
    print("\nProcessing text features (likes and dislikes)...")
    
    # Handle missing text data
    likes_text = df['self_description_likes'].fillna('').astype(str)
    dislikes_text = df['self_description_dislikes'].fillna('').astype(str)
    
    # TF-IDF vectorization for likes (max 50 features)
    likes_vectorizer = TfidfVectorizer(max_features=50, stop_words='english', min_df=2)
    likes_features = likes_vectorizer.fit_transform(likes_text).toarray()
    print(f"  Likes: {likes_features.shape[1]} TF-IDF features")
    
    # TF-IDF vectorization for dislikes (max 50 features)
    dislikes_vectorizer = TfidfVectorizer(max_features=50, stop_words='english', min_df=2)
    dislikes_features = dislikes_vectorizer.fit_transform(dislikes_text).toarray()
    print(f"  Dislikes: {dislikes_features.shape[1]} TF-IDF features")
    
    # Combine all user features: [age, gender, occupation, likes_tfidf, dislikes_tfidf]
    basic_features = user_df[['age_scaled', 'gender_encoded', 'occupation_encoded']].values
    user_features = np.concatenate([basic_features, likes_features, dislikes_features], axis=1)
    print(f"\nTotal user features: {user_features.shape[1]} dimensions")
    
    # Movie features: Extract from 'genres' column (one-hot encoded genres)
    print("\nProcessing movie features...")
    
    # Get all unique genres
    all_genres = set()
    for genres_str in df['genres'].dropna():
        genres = genres_str.split('|')
        all_genres.update(genres)
    all_genres = sorted(list(all_genres))
    
    print(f"Found {len(all_genres)} unique genres: {all_genres}")
    
    # One-hot encode genres
    genre_features = np.zeros((len(df), len(all_genres)))
    for i, genres_str in enumerate(df['genres']):
        if pd.notna(genres_str):
            genres = genres_str.split('|')
            for genre in genres:
                if genre in all_genres:
                    genre_idx = all_genres.index(genre)
                    genre_features[i, genre_idx] = 1
    
    movie_features = genre_features
    
    # Labels: Create binary labels (1 if rating >= 4, else 0)
    print("\nCreating labels...")
    if 'rating' in df.columns:
        labels = (df['rating'] >= 4.0).astype(float).values
    else:
        # If no rating, assume all interactions are positive
        labels = np.ones(len(df))
    
    positive_ratio = labels.mean()
    print(f"Positive interaction ratio: {positive_ratio:.2%}")
    
    # Save metadata
    metadata = {
        'gender_encoder': gender_encoder,
        'occupation_encoder': occupation_encoder,
        'age_scaler': age_scaler,
        'likes_vectorizer': likes_vectorizer,
        'dislikes_vectorizer': dislikes_vectorizer,
        'all_genres': all_genres,
        'user_feature_dim': user_features.shape[1],
        'movie_feature_dim': movie_features.shape[1]
    }
    
    os.makedirs(artifacts_dir, exist_ok=True)
    joblib.dump(metadata, os.path.join(artifacts_dir, 'feature_metadata.pkl'))
    print(f"\n✓ Saved feature metadata to {artifacts_dir}/feature_metadata.pkl")
    
    print(f"\nFeature shapes:")
    print(f"  User features: {user_features.shape}")
    print(f"  Movie features: {movie_features.shape}")
    print(f"  Labels: {labels.shape}")
    
    return user_features, movie_features, labels, metadata


def main():
    parser = argparse.ArgumentParser(description='Train Two-Tower NN model')
    parser.add_argument('--data', type=str, default='data/merged_data.csv', help='Path to merged data')
    parser.add_argument('--output-dir', type=str, default='models', help='Output directory for models')
    parser.add_argument('--embedding-dim', type=int, default=64, help='Embedding dimension')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu or cuda)')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("TWO-TOWER NEURAL NETWORK TRAINING")
    print("="*70)
    
    # Load data
    print(f"\nLoading data from {args.data}...")
    df = pd.read_csv(args.data)
    print(f"✓ Loaded {len(df)} interactions")
    
    # Prepare features
    user_features, movie_features, labels, metadata = prepare_features(df, args.output_dir)
    
    # Train-test split
    print("\nSplitting data...")
    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42, stratify=labels)
    
    # Create datasets
    train_dataset = MovieInteractionDataset(
        user_features[train_idx],
        movie_features[train_idx],
        labels[train_idx]
    )
    val_dataset = MovieInteractionDataset(
        user_features[val_idx],
        movie_features[val_idx],
        labels[val_idx]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"✓ Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    
    # Create model
    print("\n" + "="*70)
    print("MODEL ARCHITECTURE")
    print("="*70)
    
    model = TwoTowerModel(
        user_input_dim=metadata['user_feature_dim'],
        movie_input_dim=metadata['movie_feature_dim'],
        embedding_dim=args.embedding_dim,
        user_hidden_dims=[128, 64],
        movie_hidden_dims=[128, 64],
        dropout=0.2
    )
    
    print(f"\nUser Tower:")
    print(f"  Input: {metadata['user_feature_dim']} → Hidden: [128, 64] → Embedding: {args.embedding_dim}")
    print(f"\nMovie Tower:")
    print(f"  Input: {metadata['movie_feature_dim']} → Hidden: [128, 64] → Embedding: {args.embedding_dim}")
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    print("\n" + "="*70)
    print("TRAINING")
    print("="*70)
    
    trainer = TwoTowerTrainer(model, device=args.device, learning_rate=args.learning_rate)
    trainer.fit(train_loader, val_loader, epochs=args.epochs)
    
    # Save model
    model_path = os.path.join(args.output_dir, 'two_tower_model.pt')
    torch.save(model.state_dict(), model_path)
    print(f"\n✓ Saved model to {model_path}")
    
    # Save training history
    history_path = os.path.join(args.output_dir, 'training_history.pkl')
    joblib.dump(trainer.history, history_path)
    print(f"✓ Saved training history to {history_path}")
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)


if __name__ == '__main__':
    main()

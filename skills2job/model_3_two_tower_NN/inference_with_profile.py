"""
Two-Tower NN Inference with Profile-Based User Embeddings

Computes user embeddings dynamically from user profiles:
- Demographics: age, gender, occupation
- Text preferences: self_description_likes, self_description_dislikes (TF-IDF)

No need for pre-computed user IDs - solves cold-start problem.

Usage:
  # Get recommendations for a user profile
  python inference_with_profile.py --age 25 --gender M --occupation student --top-k 10
  
  # Using user ID (fetches profile from API including likes/dislikes)
  python inference_with_profile.py --user-id 79185 --top-k 10
"""

import argparse
import os
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import torch
import joblib

from training import TwoTowerModel


class TwoTowerInference:
    """Profile-based inference for Two-Tower NN recommendations"""
    
    def __init__(self, model_dir: str, device: str = 'cpu'):
        """
        Load trained model and metadata
        
        Args:
            model_dir: Directory containing model files
            device: 'cpu' or 'cuda'
        """
        self.device = device
        self.model_dir = model_dir
        
        # Load metadata
        metadata_path = os.path.join(model_dir, 'feature_metadata.pkl')
        self.metadata = joblib.load(metadata_path)
        
        # Load model
        self.model = TwoTowerModel(
            user_input_dim=self.metadata['user_feature_dim'],
            movie_input_dim=self.metadata['movie_feature_dim'],
            embedding_dim=64
        )
        
        model_path = os.path.join(model_dir, 'two_tower_model.pt')
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device)
        self.model.eval()
        
        print(f"✓ Loaded Two-Tower model from {model_dir}")
        print(f"  User feature dim: {self.metadata['user_feature_dim']}")
        print(f"  Movie feature dim: {self.metadata['movie_feature_dim']}")
    
    def profile_to_features(self, profile: Dict) -> np.ndarray:
        """
        Convert user profile to feature vector
        
        Args:
            profile: Dict with keys 'age', 'gender', 'occupation', 
                     'self_description_likes', 'self_description_dislikes'
        
        Returns:
            features: [user_feature_dim] numpy array
        """
        age = profile['age']
        gender = profile['gender']
        occupation = profile['occupation']
        likes = profile.get('self_description_likes', '') or ""
        dislikes = profile.get('self_description_dislikes', '') or ""
        
        # Encode basic features
        gender_encoded = self.metadata['gender_encoder'].transform([gender])[0]
        occupation_encoded = self.metadata['occupation_encoder'].transform([occupation])[0]
        age_scaled = self.metadata['age_scaler'].transform([[age]])[0][0]
        
        # Extract text features
        likes_features = self.metadata['likes_vectorizer'].transform([likes]).toarray()[0]
        dislikes_features = self.metadata['dislikes_vectorizer'].transform([dislikes]).toarray()[0]
        
        # Combine all features
        return np.concatenate([
            [age_scaled, gender_encoded, occupation_encoded],
            likes_features,
            dislikes_features
        ])
    
    def compute_user_embedding(self, profile: Dict) -> np.ndarray:
        """
        Compute user embedding from profile
        
        Args:
            profile: Dict with keys 'age', 'gender', 'occupation',
                     'self_description_likes', 'self_description_dislikes'
        
        Returns:
            embedding: [embedding_dim] numpy array
        """
        features = self.profile_to_features(profile)
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            embedding = self.model.get_user_embedding(features_tensor)
        
        return embedding.cpu().numpy()[0]
    
    def movie_to_features(self, genres: str) -> np.ndarray:
        """
        Convert movie genres to feature vector
        
        Args:
            genres: Pipe-separated genre string (e.g., 'Action|Adventure')
        
        Returns:
            features: [movie_feature_dim] numpy array
        """
        all_genres = self.metadata['all_genres']
        features = np.zeros(len(all_genres))
        
        if pd.notna(genres):
            genre_list = genres.split('|')
            for genre in genre_list:
                if genre in all_genres:
                    genre_idx = all_genres.index(genre)
                    features[genre_idx] = 1
        
        return features
    
    def recommend_for_user(
        self,
        user_profile: Dict,
        movies_df: pd.DataFrame,
        top_k: int = 10,
        exclude_watched: Optional[List[int]] = None
    ) -> List[Tuple[int, str, float]]:
        """
        Get movie recommendations for a user profile
        
        Args:
            user_profile: Dict with keys 'age', 'gender', 'occupation',
                         'self_description_likes', 'self_description_dislikes'
            movies_df: DataFrame with 'movieid', 'title', 'genres'
            top_k: Number of recommendations
            exclude_watched: List of movie IDs to exclude
        
        Returns:
            List of (movieid, title, score) tuples
        """
        # Compute user embedding
        user_embedding = self.compute_user_embedding(user_profile)
        user_embedding_tensor = torch.FloatTensor(user_embedding).unsqueeze(0).to(self.device)
        
        # Compute movie embeddings
        movie_features = np.array([
            self.movie_to_features(genres) 
            for genres in movies_df['genres']
        ])
        movie_features_tensor = torch.FloatTensor(movie_features).to(self.device)
        
        with torch.no_grad():
            movie_embeddings = self.model.get_movie_embedding(movie_features_tensor)
        
        # Compute scores: dot product between user embedding and movie embeddings
        user_embedding_expanded = user_embedding_tensor.expand(movie_embeddings.size(0), -1)
        scores = torch.sum(user_embedding_expanded * movie_embeddings, dim=1)
        scores = torch.sigmoid(scores)  # Apply sigmoid for probabilities
        scores = scores.cpu().numpy()
        
        # Filter out watched movies
        if exclude_watched:
            watched_indices = movies_df[movies_df['movieid'].isin(exclude_watched)].index
            scores[watched_indices] = -np.inf
        
        # Get top-k
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        recommendations = []
        for idx in top_indices:
            movie_id = movies_df.iloc[idx]['movieid']
            title = movies_df.iloc[idx]['title']
            score = scores[idx]
            recommendations.append((movie_id, title, score))
        
        return recommendations


def load_movies_catalog(data_dir: str = 'data') -> pd.DataFrame:
    """Load movies catalog from merged_data.csv"""
    merged_path = os.path.join(data_dir, 'merged_data.csv')
    df = pd.read_csv(merged_path)
    
    # Get unique movies
    movies_df = df[['movieid', 'title', 'genres']].drop_duplicates(subset=['movieid'])
    movies_df = movies_df.reset_index(drop=True)
    
    return movies_df


def fetch_user_profile(user_id: str) -> Optional[Dict]:
    """Fetch user profile from API (for testing)"""
    from fetch_user_data import fetch_single_user
    return fetch_single_user(user_id)


def main():
    parser = argparse.ArgumentParser(
        description='Get movie recommendations using Two-Tower NN with user profile',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Recommend using profile
  python inference_with_profile.py --age 25 --gender M --occupation student --top-k 10
  
  # Recommend using user ID (fetches profile from API)
  python inference_with_profile.py --user-id 79185 --top-k 10
        """
    )
    
    parser.add_argument('--user-id', type=str, help='User ID (fetches profile from API)')
    parser.add_argument('--age', type=int, help='User age')
    parser.add_argument('--gender', type=str, choices=['M', 'F'], help='User gender')
    parser.add_argument('--occupation', type=str, help='User occupation')
    parser.add_argument('--top-k', type=int, default=10, help='Number of recommendations')
    parser.add_argument('--model-dir', type=str, default='models', help='Model directory')
    parser.add_argument('--data-dir', type=str, default='data', help='Data directory')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu or cuda)')
    
    args = parser.parse_args()
    
    # Get user profile
    if args.user_id:
        print(f"\nFetching profile for user {args.user_id}...")
        profile = fetch_user_profile(args.user_id)
        if not profile:
            print(f"❌ Failed to fetch profile for user {args.user_id}")
            return
    elif args.age and args.gender and args.occupation:
        profile = {
            'age': args.age,
            'gender': args.gender,
            'occupation': args.occupation
        }
    else:
        print("❌ Provide either --user-id or (--age, --gender, --occupation)")
        return
    
    print("\n" + "="*70)
    print("USER PROFILE")
    print("="*70)
    for key, value in profile.items():
        print(f"  {key:20s}: {value}")
    
    # Load inference engine
    print("\n" + "="*70)
    print("LOADING MODEL")
    print("="*70)
    inference_engine = TwoTowerInference(args.model_dir, device=args.device)
    
    # Load movies
    print("\nLoading movies catalog...")
    movies_df = load_movies_catalog(args.data_dir)
    print(f"✓ Loaded {len(movies_df)} movies")
    
    # Get recommendations
    print("\n" + "="*70)
    print("GENERATING RECOMMENDATIONS")
    print("="*70)
    
    recommendations = inference_engine.recommend_for_user(
        user_profile=profile,
        movies_df=movies_df,
        top_k=args.top_k
    )
    
    print(f"\nTop {args.top_k} recommendations:")
    print(f"{'Rank':<6} {'Movie ID':<10} {'Score':<8} {'Title'}")
    print("-" * 70)
    
    for i, (movie_id, title, score) in enumerate(recommendations, 1):
        print(f"{i:<6} {movie_id:<10} {score:.4f}   {title}")
    
    print("\n" + "="*70)


if __name__ == '__main__':
    main()

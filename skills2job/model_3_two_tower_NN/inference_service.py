"""
Inference Service Orchestrator - Two-Tower NN

Supports two modes:
1. CSV mode (testing): Fetches profiles using fetch_user_data.py → API
2. Redis mode (production): Fetches profiles from Redis

Usage:
  # CSV mode (testing - uses API)
  python inference_service.py --mode csv --user-id 79185 --top-k 10
  
  # Redis mode (production - when software team completes pipeline)
  python inference_service.py --mode redis --user-id 79185 --top-k 10
"""

import argparse
import sys
from typing import Dict, Optional, List

from inference_with_profile import TwoTowerInference, load_movies_catalog
from fetch_user_data import fetch_single_user


class InferenceServiceOrchestrator:
    """Orchestrates inference with profile fetching from CSV or Redis"""
    
    def __init__(
        self,
        mode: str,
        model_dir: str = 'models',
        data_dir: str = 'data',
        redis_host: str = 'localhost',
        redis_port: int = 6379,
        device: str = 'cpu'
    ):
        """
        Initialize inference service
        
        Args:
            mode: 'csv' (testing) or 'redis' (production)
            model_dir: Directory with trained models
            data_dir: Directory with data files
            redis_host: Redis host (for redis mode)
            redis_port: Redis port (for redis mode)
            device: 'cpu' or 'cuda'
        """
        self.mode = mode
        self.data_dir = data_dir
        
        print(f"\n{'='*70}")
        print(f"INFERENCE SERVICE INITIALIZATION")
        print(f"{'='*70}")
        print(f"Mode: {mode.upper()}")
        
        # Load inference engine
        print("\nLoading Two-Tower model...")
        self.inference_engine = TwoTowerInference(model_dir, device=device)
        
        # Load movies catalog
        print("\nLoading movies catalog...")
        self.movies_df = load_movies_catalog(data_dir)
        print(f"✓ Loaded {len(self.movies_df)} movies")
        
        # Initialize Redis client if needed
        self.redis_client = None
        if mode == 'redis':
            from redis_client import RedisProfileClient
            print(f"\nConnecting to Redis at {redis_host}:{redis_port}...")
            try:
                self.redis_client = RedisProfileClient(host=redis_host, port=redis_port)
            except Exception as e:
                print(f"❌ Failed to connect to Redis: {e}")
                print("\nFalling back to CSV mode for testing.")
                self.mode = 'csv'
        
        print(f"\n✓ Inference service ready (mode={self.mode})")
    
    def fetch_profile_csv(self, user_id: str) -> Optional[Dict]:
        """Fetch profile using API (testing mode)"""
        print(f"\n[CSV Mode] Fetching profile from API for user {user_id}...")
        profile = fetch_single_user(user_id)
        
        if profile:
            print(f"✓ Profile fetched:")
            for key, value in profile.items():
                print(f"    {key:20s}: {value}")
        
        return profile
    
    def fetch_profile_redis(self, user_id: str) -> Optional[Dict]:
        """Fetch profile from Redis (production mode)"""
        print(f"\n[Redis Mode] Fetching profile from Redis for user {user_id}...")
        
        if self.redis_client is None:
            print("❌ Redis client not initialized")
            return None
        
        user_info = self.redis_client.get_user_info(user_id, include_watched=True)
        
        if user_info is None:
            print(f"❌ Profile not found in Redis for user {user_id}")
            return None
        
        profile = user_info['profile']
        watched = user_info.get('watched', [])
        
        print(f"✓ Profile fetched:")
        for key, value in profile.items():
            print(f"    {key:20s}: {value}")
        print(f"    Watched movies: {len(watched)} movies")
        
        # Store watched for filtering
        profile['_watched'] = watched
        
        return profile
    
    def get_recommendations(
        self,
        user_id: str,
        top_k: int = 10
    ) -> List[tuple]:
        """
        Get recommendations for user
        
        Args:
            user_id: User ID
            top_k: Number of recommendations
        
        Returns:
            List of (movie_id, title, score) tuples
        """
        # Fetch profile based on mode
        if self.mode == 'csv':
            profile = self.fetch_profile_csv(user_id)
        elif self.mode == 'redis':
            profile = self.fetch_profile_redis(user_id)
        else:
            print(f"❌ Invalid mode: {self.mode}")
            return []
        
        if profile is None:
            print(f"❌ Failed to fetch profile for user {user_id}")
            return []
        
        # Extract watched movies for filtering
        watched_movies = profile.pop('_watched', None)
        
        # Generate recommendations
        print(f"\n{'='*70}")
        print(f"GENERATING RECOMMENDATIONS")
        print(f"{'='*70}")
        
        recommendations = self.inference_engine.recommend_for_user(
            user_profile=profile,
            movies_df=self.movies_df,
            top_k=top_k,
            exclude_watched=watched_movies
        )
        
        return recommendations
    
    def recommend_batch(
        self,
        user_ids: List[str],
        top_k: int = 10
    ) -> Dict[str, List[tuple]]:
        """
        Get recommendations for multiple users
        
        Args:
            user_ids: List of user IDs
            top_k: Number of recommendations per user
        
        Returns:
            Dict mapping user_id → list of recommendations
        """
        results = {}
        
        for user_id in user_ids:
            print(f"\n{'='*70}")
            print(f"Processing user {user_id}")
            print(f"{'='*70}")
            
            try:
                recommendations = self.get_recommendations(user_id, top_k)
                results[user_id] = recommendations
            except Exception as e:
                print(f"❌ Error processing user {user_id}: {e}")
                results[user_id] = []
        
        return results


def main():
    parser = argparse.ArgumentParser(
        description='Two-Tower NN Inference Service with CSV/Redis modes',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  csv   - Testing mode: Fetch profiles from API (via fetch_user_data.py)
  redis - Production mode: Fetch profiles from Redis (when software team ready)

Examples:
  # Single user (CSV mode - testing)
  python inference_service.py --mode csv --user-id 79185 --top-k 10
  
  # Single user (Redis mode - production)
  python inference_service.py --mode redis --user-id 79185 --top-k 10
  
  # Batch users (CSV mode)
  python inference_service.py --mode csv --user-ids 79185,12345,67890 --top-k 5
        """
    )
    
    parser.add_argument('--mode', type=str, required=True, choices=['csv', 'redis'], 
                        help='Profile fetch mode: csv (testing) or redis (production)')
    parser.add_argument('--user-id', type=str, help='Single user ID')
    parser.add_argument('--user-ids', type=str, help='Comma-separated user IDs for batch')
    parser.add_argument('--top-k', type=int, default=10, help='Number of recommendations')
    parser.add_argument('--model-dir', type=str, default='models', help='Model directory')
    parser.add_argument('--data-dir', type=str, default='data', help='Data directory')
    parser.add_argument('--redis-host', type=str, default='localhost', help='Redis host')
    parser.add_argument('--redis-port', type=int, default=6379, help='Redis port')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu or cuda)')
    
    args = parser.parse_args()
    
    if not args.user_id and not args.user_ids:
        print("❌ Provide either --user-id or --user-ids")
        sys.exit(1)
    
    # Initialize service
    service = InferenceServiceOrchestrator(
        mode=args.mode,
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        redis_host=args.redis_host,
        redis_port=args.redis_port,
        device=args.device
    )
    
    # Process requests
    if args.user_id:
        # Single user
        recommendations = service.get_recommendations(args.user_id, args.top_k)
        
        print(f"\n{'='*70}")
        print(f"RECOMMENDATIONS FOR USER {args.user_id}")
        print(f"{'='*70}")
        print(f"{'Rank':<6} {'Movie ID':<10} {'Score':<8} {'Title'}")
        print("-" * 70)
        
        for i, (movie_id, title, score) in enumerate(recommendations, 1):
            print(f"{i:<6} {movie_id:<10} {score:.4f}   {title}")
    
    else:
        # Batch users
        user_ids = args.user_ids.split(',')
        results = service.recommend_batch(user_ids, args.top_k)
        
        print(f"\n{'='*70}")
        print(f"BATCH RECOMMENDATIONS SUMMARY")
        print(f"{'='*70}")
        
        for user_id, recommendations in results.items():
            print(f"\nUser {user_id}: {len(recommendations)} recommendations")
            for i, (movie_id, title, score) in enumerate(recommendations[:3], 1):
                print(f"  {i}. {title} (score={score:.4f})")
    
    print(f"\n{'='*70}")
    print("COMPLETE")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()

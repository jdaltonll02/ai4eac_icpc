"""
Redis Client for Production User Profile Retrieval

When software team implements their Kafka→Redis pipeline, this client
will fetch user profiles from Redis using the user ID from requests.

Redis Schema (Expected from Software Team):
  - Key: user:profile:{user_id}
  - Value: JSON with {age, gender, occupation, ...}
  
  - Key: user:profile:{user_id}:watched
  - Value: SET of movie IDs

Usage:
  from redis_client import RedisProfileClient
  
  client = RedisProfileClient(host='localhost', port=6379)
  profile = client.get_user_profile(user_id='79185')
  watched = client.get_user_watched_movies(user_id='79185')
"""

import json
from typing import Dict, List, Optional
import redis


class RedisProfileClient:
    """Client for fetching user profiles from Redis (production)"""
    
    def __init__(
        self,
        host: str = 'localhost',
        port: int = 6379,
        db: int = 0,
        password: Optional[str] = None,
        decode_responses: bool = True
    ):
        """
        Initialize Redis client
        
        Args:
            host: Redis server host
            port: Redis server port
            db: Redis database number
            password: Redis password (if required)
            decode_responses: Decode responses to strings
        """
        self.client = redis.Redis(
            host=host,
            port=port,
            db=db,
            password=password,
            decode_responses=decode_responses
        )
        
        try:
            self.client.ping()
            print(f"✓ Connected to Redis at {host}:{port}")
        except redis.ConnectionError as e:
            print(f"❌ Failed to connect to Redis: {e}")
            raise
    
    def get_user_profile(self, user_id: str) -> Optional[Dict]:
        """
        Fetch user profile from Redis
        
        Args:
            user_id: User ID
        
        Returns:
            Profile dict with {age, gender, occupation, ...} or None if not found
        """
        key = f"user:profile:{user_id}"
        
        try:
            profile_json = self.client.get(key)
            
            if profile_json is None:
                print(f"⚠️  User profile not found for user_id={user_id}")
                return None
            
            profile = json.loads(profile_json)
            return profile
        
        except Exception as e:
            print(f"❌ Error fetching profile for user_id={user_id}: {e}")
            return None
    
    def get_user_watched_movies(self, user_id: str) -> List[int]:
        """
        Fetch list of movies watched by user
        
        Args:
            user_id: User ID
        
        Returns:
            List of movie IDs (integers)
        """
        key = f"user:profile:{user_id}:watched"
        
        try:
            watched_ids = self.client.smembers(key)
            
            if not watched_ids:
                return []
            
            # Convert to integers
            return [int(movie_id) for movie_id in watched_ids]
        
        except Exception as e:
            print(f"❌ Error fetching watched movies for user_id={user_id}: {e}")
            return []
    
    def get_user_info(self, user_id: str, include_watched: bool = True) -> Optional[Dict]:
        """
        Get complete user info (profile + watched movies)
        
        Args:
            user_id: User ID
            include_watched: Whether to include watched movies list
        
        Returns:
            Dict with 'profile' and optionally 'watched' keys
        """
        profile = self.get_user_profile(user_id)
        
        if profile is None:
            return None
        
        result = {'profile': profile}
        
        if include_watched:
            watched = self.get_user_watched_movies(user_id)
            result['watched'] = watched
        
        return result
    
    def set_user_profile(self, user_id: str, profile: Dict) -> bool:
        """
        Store user profile in Redis (for testing/debugging)
        
        Args:
            user_id: User ID
            profile: Profile dict
        
        Returns:
            True if successful
        """
        key = f"user:profile:{user_id}"
        
        try:
            profile_json = json.dumps(profile)
            self.client.set(key, profile_json)
            return True
        except Exception as e:
            print(f"❌ Error storing profile for user_id={user_id}: {e}")
            return False
    
    def add_watched_movie(self, user_id: str, movie_id: int) -> bool:
        """
        Add a movie to user's watched list (for testing/debugging)
        
        Args:
            user_id: User ID
            movie_id: Movie ID
        
        Returns:
            True if successful
        """
        key = f"user:profile:{user_id}:watched"
        
        try:
            self.client.sadd(key, movie_id)
            return True
        except Exception as e:
            print(f"❌ Error adding watched movie for user_id={user_id}: {e}")
            return False


def test_redis_connection():
    """Test Redis connection and basic operations"""
    print("\n" + "="*70)
    print("REDIS CONNECTION TEST")
    print("="*70)
    
    try:
        client = RedisProfileClient(host='localhost', port=6379)
        
        # Test write
        test_profile = {
            'age': 25,
            'gender': 'M',
            'occupation': 'student'
        }
        client.set_user_profile('test_user_123', test_profile)
        client.add_watched_movie('test_user_123', 1)
        client.add_watched_movie('test_user_123', 2)
        
        # Test read
        retrieved_profile = client.get_user_profile('test_user_123')
        watched_movies = client.get_user_watched_movies('test_user_123')
        
        print("\n✓ Redis connection successful")
        print(f"  Retrieved profile: {retrieved_profile}")
        print(f"  Watched movies: {watched_movies}")
        
        return True
    
    except Exception as e:
        print(f"\n❌ Redis connection failed: {e}")
        print("\nNote: Redis is not required for testing with CSV mode.")
        print("      Software team will set up Redis for production.")
        return False


if __name__ == '__main__':
    test_redis_connection()

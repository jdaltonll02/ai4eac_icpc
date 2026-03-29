"""
Fetch user profiles from the course API

Reads unique user IDs from merged data and queries http://128.2.220.241:8080/user
in batches of 200. This tests against the actual API endpoint that the software
team will be using when they implement their Kafka→Redis pipeline.

Usage:
  # Fetch batch of profiles and save to CSV
  python fetch_user_data.py
  
  # Fetch single user profile for inference testing
  python fetch_user_data.py --user-id 79185
  
  # Batch with custom settings
  python fetch_user_data.py --batch-size 100 --delay 2
"""

import argparse
import csv
import os
import time
from typing import Optional, Union, List, Dict, Any

import requests

API_BASE = "http://128.2.220.241:8080/user"
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "data")
OUTPUT_FILE = os.path.join(DATA_DIR, "preprocessed", "users.csv")

BATCH_SIZE = 200
DELAY_BETWEEN_BATCHES = 1  # seconds, to avoid rate limiting


def collect_user_ids_from_merged_data() -> set:
    """Collect unique user IDs from merged_data.csv"""
    user_ids = set()
    merged_data_path = os.path.join(SCRIPT_DIR, "data", "merged_data.csv")
    
    if not os.path.exists(merged_data_path):
        print(f"❌ merged_data.csv not found at {merged_data_path}")
        return user_ids
    
    try:
        import pandas as pd
        df = pd.read_csv(merged_data_path)
        user_ids = set(df['userid'].astype(str).unique())
        print(f"✓ Collected {len(user_ids)} unique user IDs from merged_data.csv")
    except Exception as e:
        print(f"❌ Error reading merged_data.csv: {e}")
    
    return user_ids


def fetch_single_user(user_id: Union[int, str]) -> Optional[Dict[str, Any]]:
    """
    Fetch profile for a single user from the API.
    
    Args:
        user_id: User ID to fetch
        
    Returns:
        User profile dict or None if not found
        
    Raises:
        requests.exceptions.RequestException: If API call fails
    """
    url = f"{API_BASE}/{user_id}"
    try:
        print(f"  Querying API: {url}")
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        
        # API may return list or single object
        if isinstance(data, list) and len(data) > 0:
            data = data[0]
        
        return data
            
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            print(f"  ❌ User {user_id} not found on API")
            return None
        raise
    except Exception as e:
        print(f"  ❌ Error fetching user {user_id}: {e}")
        return None


def fetch_batch(user_ids: List[str]) -> List[Dict[str, Any]]:
    """Fetch a batch of user profiles from the API."""
    ids_str = ",".join(str(uid) for uid in user_ids)
    url = f"{API_BASE}/{ids_str}"
    print(f"  Querying API: {url}")
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    # API may return a single object or a list
    if isinstance(data, dict):
        return [data]
    return data


def main():
    parser = argparse.ArgumentParser(
        description='Fetch user profiles from the course API (Same source as software team)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Fetch batch of profiles from API and save to CSV
  python fetch_user_data.py
  
  # Fetch single user for testing inference
  python fetch_user_data.py --user-id 79185
  
  # Batch with smaller batch size (if rate limited)
  python fetch_user_data.py --batch-size 100 --delay 2
        """
    )
    
    parser.add_argument('--user-id', type=str, help='Fetch single user profile for inference')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE, help='IDs per batch request (max 200)')
    parser.add_argument('--delay', type=float, default=DELAY_BETWEEN_BATCHES, help='Seconds between batches')
    parser.add_argument('--output', type=str, help='Output CSV file path')
    
    args = parser.parse_args()
    
    # Single user mode (for inference testing)
    if args.user_id:
        print(f"\n{'='*70}")
        print(f"FETCHING USER PROFILE FOR INFERENCE")
        print(f"{'='*70}")
        print(f"User ID: {args.user_id}")
        profile = fetch_single_user(args.user_id)
        
        if profile:
            print(f"\n✓ Profile fetched successfully:")
            for key, value in profile.items():
                print(f"  {key:20s}: {value}")
            return profile
        else:
            print(f"\n❌ Failed to fetch user profile")
            return None
    
    # Batch mode - fetch all and save
    print(f"\n{'='*70}")
    print(f"BATCH FETCH USER PROFILES FROM API")
    print(f"{'='*70}")
    
    print("Collecting user IDs...")
    user_ids = sorted(collect_user_ids_from_merged_data(), key=lambda x: int(x) if str(x).isdigit() else x)
    
    if not user_ids:
        print("❌ No user IDs found.")
        return
    
    print(f"✓ Found {len(user_ids)} unique user IDs")
    
    # Fetch in batches
    all_profiles = []
    batches = [user_ids[i:i + args.batch_size] for i in range(0, len(user_ids), args.batch_size)]
    
    print(f"\nFetching in {len(batches)} batches of up to {args.batch_size}...")
    for i, batch in enumerate(batches):
        try:
            profiles = fetch_batch(batch)
            all_profiles.extend(profiles)
            print(f"  Batch {i + 1}/{len(batches)}: got {len(profiles)} profiles")
        except Exception as e:
            print(f"  Batch {i + 1}/{len(batches)}: ERROR - {e}")
        
        if i < len(batches) - 1:
            time.sleep(args.delay)
    
    if not all_profiles:
        print("\n❌ No profiles fetched.")
        return
    
    # Determine output file
    output_path = args.output if args.output else OUTPUT_FILE
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Write to CSV
    all_keys = set()
    for p in all_profiles:
        all_keys.update(p.keys())
    fieldnames = sorted(all_keys)
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        for profile in all_profiles:
            writer.writerow(profile)
    
    print(f"\n✓ Saved {len(all_profiles)} user profiles to {output_path}")
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    print(f"  Total profiles: {len(all_profiles)}")
    print(f"  Output file: {output_path}")
    print(f"  Profiles with data: {len([p for p in all_profiles if p])}")


if __name__ == '__main__':
    main()

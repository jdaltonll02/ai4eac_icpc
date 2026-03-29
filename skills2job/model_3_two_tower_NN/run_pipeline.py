"""
End-to-End Pipeline Runner for Two-Tower NN

Automates the complete workflow:
1. Fetch user profiles from API (optional)
2. Train Two-Tower model
3. Test inference with sample users

Usage:
  # Full pipeline (fetch data, train, test)
  python run_pipeline.py --full
  
  # Train only (assumes data exists)
  python run_pipeline.py --train-only
  
  # Test only (assumes model exists)
  python run_pipeline.py --test-only --user-id 79185
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path


def run_command(command: list, description: str):
    """Run a command and print output"""
    print(f"\n{'='*70}")
    print(f"{description}")
    print(f"{'='*70}")
    print(f"Command: {' '.join(command)}")
    print()
    
    result = subprocess.run(command, capture_output=False, text=True)
    
    if result.returncode != 0:
        print(f"\n❌ {description} failed with exit code {result.returncode}")
        return False
    
    print(f"\n✓ {description} completed successfully")
    return True


def fetch_user_profiles():
    """Step 1: Fetch user profiles from API"""
    command = [sys.executable, 'fetch_user_data.py', '--batch-size', '200', '--delay', '1']
    return run_command(command, "STEP 1: FETCH USER PROFILES FROM API")


def train_model(epochs: int = 20, batch_size: int = 256):
    """Step 2: Train Two-Tower model"""
    command = [
        sys.executable, 'training.py',
        '--data', 'data/merged_data.csv',
        '--output-dir', 'models',
        '--embedding-dim', '64',
        '--batch-size', str(batch_size),
        '--epochs', str(epochs),
        '--learning-rate', '0.001',
        '--device', 'cpu'
    ]
    return run_command(command, "STEP 2: TRAIN TWO-TOWER MODEL")


def test_inference(user_id: str = None, top_k: int = 10):
    """Step 3: Test inference"""
    if user_id:
        # Test with specific user
        command = [
            sys.executable, 'inference_service.py',
            '--mode', 'csv',
            '--user-id', user_id,
            '--top-k', str(top_k)
        ]
        desc = f"STEP 3: TEST INFERENCE (User {user_id})"
    else:
        # Test with sample user from data
        command = [
            sys.executable, 'inference_with_profile.py',
            '--age', '25',
            '--gender', 'M',
            '--occupation', 'student',
            '--top-k', str(top_k)
        ]
        desc = "STEP 3: TEST INFERENCE (Sample Profile)"
    
    return run_command(command, desc)


def check_prerequisites():
    """Check if required files exist"""
    print(f"\n{'='*70}")
    print("CHECKING PREREQUISITES")
    print(f"{'='*70}")
    
    required_files = {
        'data/merged_data.csv': 'Training data',
        'fetch_user_data.py': 'Profile fetcher script',
        'training.py': 'Training script',
        'inference_with_profile.py': 'Inference script',
        'inference_service.py': 'Inference service',
        'requirements.txt': 'Dependencies'
    }
    
    all_exist = True
    for file_path, description in required_files.items():
        exists = os.path.exists(file_path)
        status = "✓" if exists else "❌"
        print(f"  {status} {description:30s} ({file_path})")
        
        if not exists:
            all_exist = False
    
    if not all_exist:
        print("\n❌ Some required files are missing")
        return False
    
    print("\n✓ All prerequisites satisfied")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='End-to-end pipeline for Two-Tower NN recommendation system',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Pipeline Steps:
  1. Fetch user profiles from API (optional)
  2. Train Two-Tower model
  3. Test inference with sample users

Examples:
  # Full pipeline
  python run_pipeline.py --full
  
  # Train only
  python run_pipeline.py --train-only --epochs 30
  
  # Test only
  python run_pipeline.py --test-only --user-id 79185
  
  # Train and test
  python run_pipeline.py --train --test --user-id 12345
        """
    )
    
    parser.add_argument('--full', action='store_true', help='Run complete pipeline (fetch, train, test)')
    parser.add_argument('--fetch', action='store_true', help='Fetch user profiles from API')
    parser.add_argument('--train', action='store_true', help='Train model')
    parser.add_argument('--train-only', action='store_true', help='Train only (skip fetch and test)')
    parser.add_argument('--test', action='store_true', help='Test inference')
    parser.add_argument('--test-only', action='store_true', help='Test only (skip fetch and train)')
    parser.add_argument('--user-id', type=str, help='User ID for testing')
    parser.add_argument('--epochs', type=int, default=20, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=256, help='Training batch size')
    parser.add_argument('--top-k', type=int, default=10, help='Number of recommendations')
    
    args = parser.parse_args()
    
    # Check prerequisites
    if not check_prerequisites():
        sys.exit(1)
    
    # Determine what to run
    run_fetch = args.full or args.fetch
    run_train = args.full or args.train or args.train_only
    run_test = args.full or args.test or args.test_only
    
    if not (run_fetch or run_train or run_test):
        print("\n❌ No action specified. Use --full, --train, --test, or --help")
        sys.exit(1)
    
    print(f"\n{'='*70}")
    print("TWO-TOWER NN PIPELINE")
    print(f"{'='*70}")
    print(f"Fetch profiles: {run_fetch}")
    print(f"Train model: {run_train}")
    print(f"Test inference: {run_test}")
    
    # Execute pipeline
    success = True
    
    if run_fetch:
        success = fetch_user_profiles()
        if not success:
            print("\n⚠️  Profile fetch failed, but continuing (may use existing data)")
    
    if run_train and success:
        success = train_model(epochs=args.epochs, batch_size=args.batch_size)
        if not success:
            print("\n❌ Training failed. Stopping pipeline.")
            sys.exit(1)
    
    if run_test and success:
        success = test_inference(user_id=args.user_id, top_k=args.top_k)
        if not success:
            print("\n❌ Inference test failed.")
            sys.exit(1)
    
    # Summary
    print(f"\n{'='*70}")
    print("PIPELINE COMPLETE")
    print(f"{'='*70}")
    
    if success:
        print("\n✓ All steps completed successfully!")
        print("\nNext steps:")
        print("  1. Review training history: models/training_history.pkl")
        print("  2. Test with different users: python inference_service.py --mode csv --user-id <ID>")
        print("  3. When Redis ready: python inference_service.py --mode redis --user-id <ID>")
    else:
        print("\n⚠️  Pipeline completed with warnings. Check logs above.")
    
    print(f"\n{'='*70}")


if __name__ == '__main__':
    main()

#!/bin/bash
# Inference for the two-tower profile-based model with frequency ensemble
python3 infer.py --model_dir models --data ../data/raw/Test.csv --train_data ../data/raw/Train.csv --output models/submission.csv --config config.yml --alpha 0.6

#!/bin/bash
# Train the two-tower profile-based model
python3 train.py --data data/Train.csv --output-dir models --config config.yml

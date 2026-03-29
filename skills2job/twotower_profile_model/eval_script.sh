#!/bin/bash
# Evaluate predictions for the two-tower profile-based model
python3 evaluate.py --predictions predictions.csv --k 5

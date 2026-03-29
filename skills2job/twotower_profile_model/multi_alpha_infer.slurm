#!/bin/bash
###########################
# Slurm job: Multi-alpha inference
###########################
#SBATCH --job-name=s2j_multi_alpha
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:30:00
#SBATCH --qos=normal
#SBATCH --constraint="A6000|A100_80GB|L40S|L40|H200"
#SBATCH --output=/home/jgibson2/projects/ai4eac_icpc/skills2job/slurm_logs/multi_alpha_%j.out
#SBATCH --error=/home/jgibson2/projects/ai4eac_icpc/skills2job/slurm_logs/multi_alpha_%j.err

set -euo pipefail

cd /home/jgibson2/projects/ai4eac_icpc/skills2job/twotower_profile_model

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export HF_HOME=/data/hf_cache/jgibson2/hf_home

PYTHON=/data/hf_cache/jgibson2/s2j_venv/bin/python

$PYTHON infer.py --model_dir models --data ../data/raw/Test.csv --train_data ../data/raw/Train.csv --output models/submission_alpha05.csv --config config.yml --alpha 0.5 &
$PYTHON infer.py --model_dir models --data ../data/raw/Test.csv --train_data ../data/raw/Train.csv --output models/submission_alpha06.csv --config config.yml --alpha 0.6 &
$PYTHON infer.py --model_dir models --data ../data/raw/Test.csv --train_data ../data/raw/Train.csv --output models/submission_alpha07.csv --config config.yml --alpha 0.7 &

wait
echo "All 3 alpha submissions done"

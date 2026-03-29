#!/bin/bash
###########################
# Slurm job: Two-tower Profile NN inference
###########################
#SBATCH --job-name=s2j_twotower_profile_infer
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH --qos=normal
#SBATCH --constraint="A6000|A100_80GB|L40S|L40|H200"
#SBATCH --output=/home/jgibson2/projects/ai4eac_icpc/skills2job/slurm_logs/twotower_profile_infer_%j.out
#SBATCH --error=/home/jgibson2/projects/ai4eac_icpc/skills2job/slurm_logs/twotower_profile_infer_%j.err

set -euo pipefail

cd /home/jgibson2/projects/ai4eac_icpc/skills2job/twotower_profile_model
mkdir -p ../slurm_logs ../data/processed

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME=/data/hf_cache/jgibson2/hf_home

/data/hf_cache/jgibson2/s2j_venv/bin/python infer.py --model_dir models --data ../data/raw/Test.csv --train_data ../data/raw/Train.csv --output models/submission.csv --config config.yml --alpha 0.75

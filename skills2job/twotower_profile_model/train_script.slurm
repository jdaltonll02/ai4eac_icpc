#!/bin/bash
###########################
# Slurm job: Two-tower Profile NN training
###########################
#SBATCH --job-name=s2j_twotower_profile_train
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --qos=normal
#SBATCH --constraint="A6000|A100_80GB|L40S|L40|H200"
#SBATCH --output=/home/jgibson2/projects/ai4eac_icpc/skills2job/slurm_logs/twotower_profile_train_%j.out
#SBATCH --error=/home/jgibson2/projects/ai4eac_icpc/skills2job/slurm_logs/twotower_profile_train_%j.err

set -euo pipefail

cd /home/jgibson2/projects/ai4eac_icpc/skills2job/twotower_profile_model
mkdir -p ../slurm_logs ../data/processed

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME=/data/hf_cache/jgibson2/hf_home

/data/hf_cache/jgibson2/s2j_venv/bin/python train.py --data ../data/raw/Train.csv --output-dir models --config config.yml --full

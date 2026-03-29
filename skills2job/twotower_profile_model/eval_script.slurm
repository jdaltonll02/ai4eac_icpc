#!/bin/bash
###########################
# Slurm job: Two-tower Profile NN evaluation
###########################
#SBATCH --job-name=s2j_twotower_profile_eval
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:30:00
#SBATCH --qos=normal
#SBATCH --output=/home/jgibson2/projects/ai4eac_icpc/skills2job/slurm_logs/twotower_profile_eval_%j.out
#SBATCH --error=/home/jgibson2/projects/ai4eac_icpc/skills2job/slurm_logs/twotower_profile_eval_%j.err

set -euo pipefail

cd /home/jgibson2/projects/ai4eac_icpc/skills2job/twotower_profile_model
mkdir -p ../slurm_logs ../data/processed

export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME=/data/hf_cache/jgibson2/hf_home

/data/hf_cache/jgibson2/s2j_venv/bin/python evaluate.py --model_dir models --data ../data/raw/Train.csv --config config.yml

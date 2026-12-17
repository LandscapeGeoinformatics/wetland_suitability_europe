#!/bin/bash
#SBATCH --job-name=reg_b_focal
#SBATCH --output=reg_b_focal_%j.log
#SBATCH --error=reg_b_focal_%j.log
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --partition=main

set -euo pipefail

module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate /path/to/conda/environment

export GOOGLE_APPLICATION_CREDENTIALS=/path/to/credentials.json

cd /path/to/sampling/

/usr/bin/time -v python extract_predictors_focal.py
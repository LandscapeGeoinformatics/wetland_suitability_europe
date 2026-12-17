#!/bin/bash
#SBATCH --job-name=reg_cf_thr_bin
#SBATCH --output=reg_cf_thr_bin_%j.log
#SBATCH --error=reg_cf_thr_bin_%j.log
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --partition=main

set -euo pipefail

module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate /path/to/conda/environment

WORKDIR=/path/to/threshold_selection/
SCRIPT="$WORKDIR/apply_thr_binary.py"

cd "$WORKDIR"
echo "Start time: $(date)"
echo "PWD: $(pwd)"
echo "Script: $SCRIPT"

/usr/bin/time -v python "$SCRIPT"

echo "End time: $(date)"
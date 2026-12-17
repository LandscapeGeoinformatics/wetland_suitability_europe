#!/bin/bash
#SBATCH --job-name=reg_b_points
#SBATCH --partition=main
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=reg_b_points_%j.log
#SBATCH --error=reg_b_points_%j.log

set -euo pipefail

# Activate Conda environment
module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate /path/to/conda/environment

# GDAL I/O optimisation
export GDAL_CACHEMAX=1024
export VSI_CACHE=TRUE

cd /path/to/sampling/

/usr/bin/time -v python training_points_reg_b.py \
  --wetlands /path/to/wetlands_intersected.tif \
  --nonwetlands /path/to/non_wetlands_intersected.tif \
  --koppen /path/to/koppen_b.tif \
  --outdir /path/to/output/ \
  --n 50000 \
  --nodata 255
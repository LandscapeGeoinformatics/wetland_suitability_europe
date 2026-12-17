#!/bin/bash
#SBATCH --job-name=reg_b_pred_tiles
#SBATCH --output=reg_b_pred_tiles_%j.log
#SBATCH --error=reg_b_pred_tiles_%j.log
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --partition=main

set -euo pipefail

module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate /path/to/conda/environment

# GCS credentials for gcsfs listing + /vsigs/ access
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/credentials.json

# Prevent thread oversubscription
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd /path/to/spatial_prediction/

echo "Starting prediction..."
/usr/bin/time -v python predict_raster.py

echo "Prediction finished. Starting merge..."

# Merge tiles
gdalbuildvrt pred_tiles_reg_b/rf_pred_reg_b.vrt pred_tiles_reg_b/*.tif

gdal_translate pred_tiles_reg_b/rf_pred_reg_b.vrt pred_tiles_reg_b/rf_pred_reg_b.tif \
  -co COMPRESS=DEFLATE \
  -co PREDICTOR=2 \
  -co ZLEVEL=6 \
  -co TILED=YES \
  -co BIGTIFF=YES

echo "Merge done"
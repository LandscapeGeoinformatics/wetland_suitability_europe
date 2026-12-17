#!/bin/bash
#SBATCH --job-name=rfecv_knndm_reg_cf
#SBATCH --output=rfecv_knndm_reg_cf_%j.log
#SBATCH --error=rfecv_knndm_reg_cf_%j.log
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --partition=main

set -euo pipefail

module load miniconda3/25.5.1
eval "$(conda shell.bash hook)"
conda activate /path/to/conda/environment

# Prevent thread over-subscription
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

WORKDIR=/path/to/model_rf/
SCRIPT="$WORKDIR/rfecv_knndm.py"

cd "$WORKDIR"

echo "Running on ${SLURM_CPUS_PER_TASK:-NA} CPUs"
echo "Memory request: ${SLURM_MEM_PER_NODE:-NA} MB"
echo "Start time: $(date)"
echo "PWD: $(pwd)"
echo "Script: $SCRIPT"
ls -lh "$SCRIPT"
echo "Files:"
ls -lh *.py || true

/usr/bin/time -v python "$SCRIPT"

echo "End time: $(date)"
#!/bin/bash
#PBS -N Deepfake_Drift_Eval
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_80:gpu_mem=40gb:mem=150gb:scratch_local=20gb
#PBS -l walltime=36:00:00
#PBS -m abe

# ============================================================
# Run model inference + drift analysis on a single eval dataset.
# Produces drift_analysis/<timestamp>_<subtitle>_<dataset>/ with:
#   - eval_profile_<...>.npz  (embeddings + labels + logits)
#   - summary.json            (drift metrics for all reference modes)
#   - per_attack_<...>.csv    (per-attack drift table)
#   - drift_{tsne,umap}_*.png (visualisations)
#
# Usage:
#   qsub -v DATASET=ASVspoof2019LADataset_single run_eval.sh
#   qsub -v DATASET=ASVspoof2021DFDataset_single run_eval.sh
#   qsub -v DATASET=ASVspoof5Dataset_single     run_eval.sh
#
# Default: ASVspoof5Dataset_single
# ============================================================

DATASET="${DATASET:-ASVspoof5Dataset_single}"

PROJECT_DIR="/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring"
export TORCH_HOME="/storage/brno2/home/xproke14/.cache/torch"
export XDG_CACHE_HOME="/storage/brno2/home/xproke14/.cache"

cd $PROJECT_DIR || { echo "Project dir not found"; exit 1; }

module load cuda
source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

echo "Running eval on dataset: $DATASET"

python3 eval.py \
    --metacentrum \
    --extractor XLSR_300M \
    --dataset "$DATASET" \
    --processor MHFA \
    --classifier FF \
    --checkpoint FF_MHFA.pt

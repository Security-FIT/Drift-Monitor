#!/bin/bash
#PBS -N Combine_Bonafide_References
#PBS -l select=1:ncpus=2:mem=16gb:scratch_local=2gb
#PBS -l walltime=24:00:00
#PBS -m abe

# ============================================================
# Combine bonafide embeddings from ASVspoof2019 LA train + ASVspoof5 train
# into a single domain-robust bonafide reference profile.
#
# Run AFTER both:
#   - drift_profiles/reference_bonafide.npz                       (already exists)
#   - drift_profiles/bonafide_embs_asvspoof5_train.npz            (from extract_asvspoof5_train_bonafide.py)
# ============================================================

PROJECT_DIR="/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring"

export TORCH_HOME="/storage/brno2/home/xproke14/.cache/torch"
export XDG_CACHE_HOME="/storage/brno2/home/xproke14/.cache"

source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

cd "$PROJECT_DIR" || { echo "Project dir not found"; exit 1; }

python3 analysis/combine_references.py

echo "Done."

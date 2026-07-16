#!/bin/bash
#PBS -N Extract_ASVspoof5_Train_Bonafide
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_80:gpu_mem=40gb:mem=150gb:scratch_local=20gb
#PBS -l walltime=36:00:00
#PBS -m abe

# ============================================================
# Extract bonafide embeddings from the ASVspoof5 TRAIN set.
# Output: drift_profiles/bonafide_embs_asvspoof5_train.npz
#
# Required for domain-robust bonafide reference (combined with
# existing reference_bonafide.npz from ASVspoof2019 LA train).
# ============================================================

PROJECT_DIR="/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring"

export TORCH_HOME="/storage/brno2/home/xproke14/.cache/torch"
export XDG_CACHE_HOME="/storage/brno2/home/xproke14/.cache"

cd "$PROJECT_DIR" || { echo "Project dir not found"; exit 1; }

module load cuda
source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

python3 extract_asvspoof5_train_bonafide.py \
    --metacentrum \
    --extractor XLSR_300M \
    --dataset ASVspoof5Dataset_single \
    --processor MHFA \
    --classifier FF \
    --checkpoint FF_MHFA.pt

echo "Done."

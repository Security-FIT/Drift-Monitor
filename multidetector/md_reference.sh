#!/bin/bash
#PBS -N MD_Reference
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_80:gpu_mem=40gb:mem=150gb:scratch_local=20gb
#PBS -l walltime=48:00:00
#PBS -m abe
#
# Stage 1 — build the real/fake reference profiles for one detector.
# Submit via drive_detector.sh (passes NAME). Manual: qsub -v NAME=FF_MHFA md_reference.sh
# Writes reference_{bonafide,spoof,all}.npz into drift_profiles/<NAME>/.

# No `set -u`: conda's MKL activation scripts reference unset vars (MKL_INTERFACE_LAYER).
set -eo pipefail

PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring}"
source "$PROJECT_DIR/multidetector/md_env.sh" "$NAME"

# Caches on the home cache dir (model download) — keep off a full scratch.
export TORCH_HOME="/storage/brno2/home/xproke14/.cache/torch"
export XDG_CACHE_HOME="/storage/brno2/home/xproke14/.cache"

module load cuda
source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

cd "$PROJECT_DIR"
mkdir -p "$DRIFT_PROFILES_DIR"

echo "[$NAME] reference (from $TRAIN_DATASET train) -> $DRIFT_PROFILES_DIR"
python3 generate_drift_reference.py \
    --metacentrum \
    --extractor  "$EXTRACTOR" \
    --processor  "$PROCESSOR" \
    --classifier "$CLASSIFIER" \
    --dataset    "$TRAIN_DATASET" \
    --checkpoint "$CHECKPOINT"

echo "[$NAME] reference done."

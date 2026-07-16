#!/bin/bash
#PBS -N MD_Eval
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_80:gpu_mem=40gb:mem=150gb:scratch_local=20gb
#PBS -l walltime=48:00:00
#PBS -m abe
#
# Stage 2 — evaluate one detector on ONE eval dataset and record the resulting
# eval-profile path. One job per dataset (submitted by drive_detector.sh).
# Manual: qsub -v NAME=FF_MHFA,DATASET=ASVspoof5Dataset_single,LABEL=ASVspoof5 md_eval.sh
#
# Reads references from drift_profiles/<NAME>/ (via DRIFT_PROFILES_DIR), writes
# the eval profile + summary.json + plots into drift_analysis/<NAME>/<session>/,
# then stores the profile path in drift_analysis/<NAME>/profile_<LABEL>.path so
# the analysis stage can locate it without depending on the timestamped dir name.

# No `set -u`: conda's MKL activation scripts reference unset vars (MKL_INTERFACE_LAYER).
set -eo pipefail

: "${DATASET:?set DATASET=<dataset class>}"
: "${LABEL:?set LABEL=<short label, e.g. 2021DF>}"

PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring}"
source "$PROJECT_DIR/multidetector/md_env.sh" "$NAME"

export TORCH_HOME="/storage/brno2/home/xproke14/.cache/torch"
export XDG_CACHE_HOME="/storage/brno2/home/xproke14/.cache"

module load cuda
source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

cd "$PROJECT_DIR"
mkdir -p "$ANALYSIS_DIR"

echo "[$NAME] eval $LABEL ($DATASET) -> $ANALYSIS_DIR"

# Capture stdout so we can read back the exact eval-profile path eval.py prints.
OUT="$(python3 eval.py \
    --metacentrum \
    --extractor  "$EXTRACTOR" \
    --processor  "$PROCESSOR" \
    --classifier "$CLASSIFIER" \
    --dataset    "$DATASET" \
    --checkpoint "$CHECKPOINT" 2>&1 | tee /dev/stderr)"

# eval.py prints: "Eval profile saved: <path>". || true so a non-match does not
# trip set -e before the explicit check below.
PROFILE_PATH="$(printf '%s\n' "$OUT" | grep -oP 'Eval profile saved:\s*\K\S+' | tail -1 || true)"
if [ -z "$PROFILE_PATH" ]; then
    echo "[$NAME] ERROR: could not determine eval profile path for $LABEL" >&2
    exit 1
fi

printf '%s\n' "$PROFILE_PATH" > "$ANALYSIS_DIR/profile_${LABEL}.path"
echo "[$NAME] eval $LABEL done -> $PROFILE_PATH"

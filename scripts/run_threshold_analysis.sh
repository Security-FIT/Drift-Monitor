#!/bin/bash
#PBS -N Drift_Threshold_Analysis
#PBS -l select=1:ncpus=4:mem=64gb:scratch_local=5gb
#PBS -l walltime=24:00:00
#PBS -m abe

# ============================================================
# Mahalanobis threshold setting and ROC curve analysis.
# Sets operational thresholds (95th and 99th percentile of
# training-bonafide self-Mahalanobis), plots ROC curves,
# reports TPR/FPR per dataset.
#
# Reference selection via REF_DIR:
#   Default: drift_profiles (2019 LA train only)
#   Robust:  qsub -v REF_DIR=/storage/.../drift_profiles_robust run_threshold_analysis.sh
# ============================================================

PROJECT_DIR="/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring"
REF_DIR="${REF_DIR:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles}"
DRIFT_ANALYSIS_DIR="/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis"

# Eval profile paths — single source of truth, see eval_profiles.env
source "${PROJECT_DIR}/scripts/eval_profiles.env"

REF_TAG="$(basename "$REF_DIR")"
OUTPUT_DIR="${DRIFT_ANALYSIS_DIR}/threshold_analysis_${REF_TAG}_$(date +%d-%m_%H-%M-%S)"

export TORCH_HOME="/storage/brno2/home/xproke14/.cache/torch"
export XDG_CACHE_HOME="/storage/brno2/home/xproke14/.cache"

source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

cd "$PROJECT_DIR" || { echo "Project dir not found"; exit 1; }

echo "Reference dir: $REF_DIR"
echo "Output:        $OUTPUT_DIR"

python3 analysis/threshold_analysis.py \
    --profiles  "$PROFILE_2019EVAL" "$PROFILE_2021DF" "$PROFILE_ASVSPOOF5" \
    --labels    2019eval 2021DF ASVspoof5 \
    --ref_dir   "$REF_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --n_bootstrap 1000

echo "Done. Results at: $OUTPUT_DIR"

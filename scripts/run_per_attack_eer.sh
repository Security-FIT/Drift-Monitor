#!/bin/bash
#PBS -N Drift_PerAttack_EER
#PBS -l select=1:ncpus=4:mem=64gb:scratch_local=5gb
#PBS -l walltime=24:00:00
#PBS -m abe

# ============================================================
# Per-attack EER computation and Wasserstein-vs-EER correlation.
# For each attack: pool that attack's spoofs + all bonafide → compute EER,
# plus Wasserstein vs the bonafide reference. Outputs Spearman/Pearson
# correlation per dataset.
#
# Reference selection via REF_DIR:
#   Default: drift_profiles (2019 LA train only)
#   Robust:  qsub -v REF_DIR=/storage/.../drift_profiles_robust run_per_attack_eer.sh
# ============================================================

# Code location — override to run a checkout on another storage when brno2 is
# full, e.g. -v PROJECT_DIR=/storage/praha2-natur/home/xproke14/Drift_monitoring/dp
PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring}"
REF_DIR="${REF_DIR:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles}"
# Output base storage — override when brno2 is full, e.g.:
#   qsub -v OUT_BASE=/storage/praha2-natur/home/xproke14/PP1_out run_per_attack_eer.sh
OUT_BASE="${OUT_BASE:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis}"
DRIFT_ANALYSIS_DIR="$OUT_BASE"

# Eval profile paths — single source of truth, see eval_profiles.env
source "${PROJECT_DIR}/scripts/eval_profiles.env"

REF_TAG="$(basename "$REF_DIR")"
OUTPUT_DIR="${DRIFT_ANALYSIS_DIR}/per_attack_eer_${REF_TAG}_$(date +%d-%m_%H-%M-%S)"

# Caches go to scratch (always writable) so plotting never tries to write to
# a full brno2 — matplotlib font cache and torch hub would otherwise ENOSPC.
export XDG_CACHE_HOME="${SCRATCHDIR:-/tmp}/.cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
mkdir -p "$MPLCONFIGDIR"

source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

cd "$PROJECT_DIR" || { echo "Project dir not found"; exit 1; }

echo "Reference dir: $REF_DIR"
echo "Output:        $OUTPUT_DIR"

python3 analysis/per_attack_eer_analysis.py \
    --profile_2019eval  "$PROFILE_2019EVAL" \
    --profile_2021DF    "$PROFILE_2021DF" \
    --profile_ASVspoof5 "$PROFILE_ASVSPOOF5" \
    --ref_dir    "$REF_DIR" \
    --output_dir "$OUTPUT_DIR"

echo "Done. Results at: $OUTPUT_DIR"

#!/bin/bash
#PBS -N Drift_Multivariate_Wass
#PBS -l select=1:ncpus=4:mem=64gb:scratch_local=5gb
#PBS -l walltime=24:00:00
#PBS -m abe

# ============================================================
# Multivariate Wasserstein comparison:
#   marginal (per-dimension average) vs Sliced Wasserstein Distance (SWD)
#
# SWD uses 1000 random projection directions. Runtime estimate:
#   ~2-5 min per dataset-level metric
#   ~30-60 min per dataset for per-attack SWD (100+ attacks × 1000 projections)
# Total: ~3-4h for all three datasets with per-attack analysis.
#
# Before submitting, set the PROFILE_* variables below.
# ============================================================

PROJECT_DIR="/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring"
REF_DIR="/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles"
DRIFT_ANALYSIS_DIR="/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis"

# Eval profile paths — single source of truth, see eval_profiles.env
source "${PROJECT_DIR}/scripts/eval_profiles.env"

OUTPUT_DIR="${DRIFT_ANALYSIS_DIR}/multivariate_wasserstein_$(date +%d-%m_%H-%M-%S)"

export TORCH_HOME="/storage/brno2/home/xproke14/.cache/torch"
export XDG_CACHE_HOME="/storage/brno2/home/xproke14/.cache"

source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

cd "$PROJECT_DIR" || { echo "Project dir not found: $PROJECT_DIR"; exit 1; }

echo "Starting multivariate Wasserstein analysis..."
echo "Output: $OUTPUT_DIR"

python3 analysis/multivariate_wasserstein.py \
    --profiles      "$PROFILE_2019EVAL" "$PROFILE_2021DF" "$PROFILE_ASVSPOOF5" \
    --labels        2019eval 2021DF ASVspoof5 \
    --metadata_keys ASVspoof2019LA_eval ASVspoof2021DF ASVspoof5 \
    --ref_dir       "$REF_DIR" \
    --output_dir    "$OUTPUT_DIR" \
    --n_projections 1000 \
    --seed 42

echo "Done. Results at: $OUTPUT_DIR"

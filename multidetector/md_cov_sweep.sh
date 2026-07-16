#!/bin/bash
#PBS -N MD_CovSweep
#PBS -l select=1:ncpus=4:mem=64gb:scratch_local=5gb
#PBS -l walltime=24:00:00
#PBS -m abe
#
# Variant B — covariance regularization sweep (offline, no GPU, no model).
# Reads drift_profiles/<det>/reference_*.npz + the eval profiles pointed to by
# drift_analysis/<det>/profile_<label>.path, for all 4 detectors sequentially.
# 64gb covers loading the largest eval profile (ASVspoof5 ~680k x 1024).
# Manual: qsub md_cov_sweep.sh
#
# No `set -u`: conda's MKL activation scripts reference unset vars.
set -eo pipefail

PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring}"
PROFILES_BASE="${PROFILES_BASE:-$PROJECT_DIR/drift_profiles}"
ANALYSIS_BASE="${ANALYSIS_BASE:-$PROJECT_DIR/drift_analysis}"
OUT="${OUT:-$PROJECT_DIR/drift_analysis/cov_sweep_$(date +%d-%m_%H-%M-%S)}"

export XDG_CACHE_HOME="${SCRATCHDIR:-/tmp}/.cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"; mkdir -p "$MPLCONFIGDIR"

source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

cd "$PROJECT_DIR"
echo "Output: $OUT"
python3 analysis/cov_regularization_sweep.py \
    --profiles_base "$PROFILES_BASE" \
    --analysis_base "$ANALYSIS_BASE" \
    --detectors FF_MHFA_2019 FF_MHFA_5 FF_AASIST_2019 FF_AASIST_5 \
    --output_dir   "$OUT"
echo "Done. Results at: $OUT"

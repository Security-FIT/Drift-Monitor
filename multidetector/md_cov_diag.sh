#!/bin/bash
#PBS -N MD_CovDiag
#PBS -l select=1:ncpus=4:mem=32gb:scratch_local=5gb
#PBS -l walltime=4:00:00
#PBS -m abe
#
# Variant A — covariance conditioning diagnostic (offline, no GPU, no model).
# Reads drift_profiles/<det>/reference_{bonafide,spoof}.npz for all 4 detectors.
# Manual: qsub md_cov_diag.sh
#
# No `set -u`: conda's MKL activation scripts reference unset vars.
set -eo pipefail

PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring}"
PROFILES_BASE="${PROFILES_BASE:-$PROJECT_DIR/drift_profiles}"
OUT="${OUT:-$PROJECT_DIR/drift_analysis/cov_diag_$(date +%d-%m_%H-%M-%S)}"

export XDG_CACHE_HOME="${SCRATCHDIR:-/tmp}/.cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"; mkdir -p "$MPLCONFIGDIR"

source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

cd "$PROJECT_DIR"
echo "Output: $OUT"
python3 analysis/analyze_covariance_conditioning.py \
    --profiles_base "$PROFILES_BASE" \
    --detectors FF_MHFA_2019 FF_MHFA_5 FF_AASIST_2019 FF_AASIST_5 \
    --output_dir   "$OUT"
echo "Done. Results at: $OUT"

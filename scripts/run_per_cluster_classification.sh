#!/bin/bash
#PBS -N Drift_PerCluster_Classification
#PBS -l select=1:ncpus=4:mem=64gb:scratch_local=5gb
#PBS -l walltime=24:00:00
#PBS -m abe

# ============================================================
# Per-cluster threshold classification — two-stage drift detection.
# For each eval sample computes (d_b, d_s) — Mahalanobis distance from
# the bonafide AND spoof reference clusters. Thresholds for each cluster
# are derived from that cluster's self-distance distribution.
#
# Each sample is classified into one of 5 categories:
#   borderline, known_bonafide, known_attack,
#   novelty_bonafide_like, novelty_spoof_like
#
# ------------------------------------------------------------
# Three reference setups are supported:
#
# Setup A — 2019-only symmetric (DEFAULT)
#   qsub run_per_cluster_classification.sh
#   → both refs from drift_profiles/
#
# Setup B — Asymmetric robust  (robust bonafide + 2019 spoof)
#   qsub -v BONAFIDE_REF=/storage/.../drift_profiles_robust/reference_bonafide.npz \
#         run_per_cluster_classification.sh
#   → bonafide from drift_profiles_robust/, spoof from drift_profiles/
#
# Setup C — Fully robust  (requires building reference_spoof.npz inside
#                          drift_profiles_robust/ first — not yet done!)
#   qsub -v REF_DIR=/storage/.../drift_profiles_robust \
#         run_per_cluster_classification.sh
#   → both refs from drift_profiles_robust/
#
# Override priority:
#   BONAFIDE_REF / SPOOF_REF  >  REF_DIR  >  default (drift_profiles)
# ============================================================

# Code location — override to run a checkout on another storage when brno2 is
# full, e.g. -v PROJECT_DIR=/storage/praha2-natur/home/xproke14/Drift_monitoring/dp
PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring}"
DEFAULT_REF_DIR="/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles"
# Output base storage — override when brno2 is full, e.g.:
#   qsub -v OUT_BASE=/storage/praha2-natur/home/xproke14/PP1_out run_per_cluster_classification.sh
OUT_BASE="${OUT_BASE:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis}"
DRIFT_ANALYSIS_DIR="$OUT_BASE"

REF_DIR="${REF_DIR:-$DEFAULT_REF_DIR}"
BONAFIDE_REF="${BONAFIDE_REF:-${REF_DIR}/reference_bonafide.npz}"
SPOOF_REF="${SPOOF_REF:-${REF_DIR}/reference_spoof.npz}"

# Eval profile paths — single source of truth, see eval_profiles.env
source "${PROJECT_DIR}/scripts/eval_profiles.env"

# Output dir tag reflects the reference combination
BONA_TAG="$(basename "$(dirname "$BONAFIDE_REF")")"
SPOOF_TAG="$(basename "$(dirname "$SPOOF_REF")")"
if [ "$BONA_TAG" = "$SPOOF_TAG" ]; then
    REF_TAG="$BONA_TAG"
else
    REF_TAG="${BONA_TAG}_x_${SPOOF_TAG}"   # asymmetric setup
fi
OUTPUT_DIR="${DRIFT_ANALYSIS_DIR}/per_cluster_${REF_TAG}_$(date +%d-%m_%H-%M-%S)"

# Caches go to scratch (always writable) so plotting never tries to write to
# a full brno2 — matplotlib font cache and torch hub would otherwise ENOSPC.
export XDG_CACHE_HOME="${SCRATCHDIR:-/tmp}/.cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
mkdir -p "$MPLCONFIGDIR"

source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

cd "$PROJECT_DIR" || { echo "Project dir not found"; exit 1; }

echo "Bonafide reference: $BONAFIDE_REF"
echo "Spoof    reference: $SPOOF_REF"
echo "Output:             $OUTPUT_DIR"

python3 analysis/per_cluster_classification.py \
    --profiles    "$PROFILE_2019EVAL" "$PROFILE_2021DF" "$PROFILE_ASVSPOOF5" \
    --labels      2019eval 2021DF ASVspoof5 \
    --bonafide_ref "$BONAFIDE_REF" \
    --spoof_ref    "$SPOOF_REF" \
    --output_dir   "$OUTPUT_DIR" \
    --percentile   95

echo "Done. Results at: $OUTPUT_DIR"

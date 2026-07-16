#!/bin/bash
# md_env.sh — resolve one detector's manifest row and export all per-detector env.
#
# Usage (always sourced, never executed):
#   source md_env.sh <name>          # or: NAME=<name> source md_env.sh
#
# Exports: EXTRACTOR PROCESSOR CLASSIFIER CHECKPOINT INDOMAIN_DATASET KNOWN_ATTACKS
#          PROJECT_DIR DRIFT_PROFILES_DIR ANALYSIS_DIR
#          EVAL_DATASETS[] EVAL_LABELS[]   (in-domain + 3 fixed out-of-domain)
#
# Override storage base (e.g. when brno2 is full) with: STORAGE_BASE=/storage/...

NAME="${1:-$NAME}"
if [ -z "$NAME" ]; then
    echo "md_env.sh: set NAME=<detector> (must match a row in detectors.tsv)" >&2
    return 1 2>/dev/null || exit 1
fi

# This file's directory — works whether sourced by full path or relative.
_MD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="$_MD_DIR/detectors.tsv"

# Pull the matching row (skip comment/blank lines), split on TAB.
_ROW="$(grep -vE '^\s*#|^\s*$' "$MANIFEST" | awk -F'\t' -v n="$NAME" '$1==n {print; exit}')"
if [ -z "$_ROW" ]; then
    echo "md_env.sh: detector '$NAME' not found in $MANIFEST" >&2
    return 1 2>/dev/null || exit 1
fi
IFS=$'\t' read -r MD_NAME EXTRACTOR PROCESSOR CLASSIFIER CHECKPOINT TRAIN_DATASET KNOWN_ATTACKS <<< "$_ROW"
export EXTRACTOR PROCESSOR CLASSIFIER CHECKPOINT TRAIN_DATASET KNOWN_ATTACKS

# Code + storage location (override with STORAGE_BASE / PROJECT_DIR via qsub -v).
STORAGE_BASE="${STORAGE_BASE:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring}"
export PROJECT_DIR="${PROJECT_DIR:-$STORAGE_BASE}"

# Per-detector namespaced locations. Trailing slash on the
# profiles dir matters: BaseFFTrainer derives the analysis dir by replacing the
# 'drift_profiles' substring with 'drift_analysis', preserving '/<name>/'.
export DRIFT_PROFILES_DIR="${STORAGE_BASE}/drift_profiles/${NAME}/"
export ANALYSIS_DIR="${STORAGE_BASE}/drift_analysis/${NAME}"

# Fixed eval matrix — the SAME 3 datasets for every detector.
# Which one is in-domain depends on the detector's training data.
export EVAL_DATASETS=("ASVspoof2019LADataset_single" "ASVspoof5Dataset_single" "InTheWildDataset_single")
export EVAL_LABELS=("2019eval" "ASVspoof5" "InTheWild")

# Mark which eval label is in-domain for this detector (the rest are out-of-domain).
case "$TRAIN_DATASET" in
    *ASVspoof2019LA*) export INDOMAIN_LABEL="2019eval" ;;
    *ASVspoof5*)      export INDOMAIN_LABEL="ASVspoof5" ;;
    *)                export INDOMAIN_LABEL="" ;;
esac

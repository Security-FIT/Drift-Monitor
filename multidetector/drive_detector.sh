#!/bin/bash
# drive_detector.sh — submit the full Drift Monitor pipeline for one detector
# as a dependency chain, so one command runs everything unattended.
#
#   Run on the Metacentrum login node (skirit), from anywhere:
#       ./drive_detector.sh FF_MHFA
#
#   Chain:  reference ──> eval(indomain) ┐
#                     ──> eval(2021DF)   ├──> analysis (stages 3-6)
#                     ──> eval(InTheWild)│
#                     ──> eval(ASVspoof5)┘
#   The 4 eval jobs run in parallel after the reference; analysis waits for all.
#
# Override storage when brno2 is full:  STORAGE_BASE=/storage/... ./drive_detector.sh <name>

set -euo pipefail

NAME="${1:?Usage: drive_detector.sh <detector-name from detectors.tsv>}"
SELF_DIR="$(cd "$(dirname "$0")" && pwd)"

# Load EVAL_DATASETS / EVAL_LABELS for this detector.
source "$SELF_DIR/md_env.sh" "$NAME"

# qsub passes NAME (and STORAGE_BASE if set) into every job.
QSUB_VARS="NAME=$NAME"
[ -n "${STORAGE_BASE:-}" ] && QSUB_VARS="$QSUB_VARS,STORAGE_BASE=$STORAGE_BASE"

echo "Detector: $NAME ($EXTRACTOR + $PROCESSOR + $CLASSIFIER, $CHECKPOINT)"

# Stage 1 — reference
JREF="$(qsub -v "$QSUB_VARS" "$SELF_DIR/md_reference.sh")"
echo "  reference        : $JREF"

# Stage 2 — one eval job per dataset, each depending on the reference
EVAL_JIDS=()
for i in "${!EVAL_DATASETS[@]}"; do
    D="${EVAL_DATASETS[$i]}"
    L="${EVAL_LABELS[$i]}"
    JE="$(qsub -W depend=afterok:"$JREF" -v "$QSUB_VARS,DATASET=$D,LABEL=$L" "$SELF_DIR/md_eval.sh")"
    echo "  eval $L : $JE  ($D)"
    EVAL_JIDS+=("$JE")
done

# Stage 3-6 — analysis, depends on ALL eval jobs
DEP="$(IFS=:; echo "${EVAL_JIDS[*]}")"
JANA="$(qsub -W depend=afterok:"$DEP" -v "$QSUB_VARS" "$SELF_DIR/md_analysis.sh")"
echo "  analysis         : $JANA  (after all eval jobs)"

echo "Submitted. Track with: qstat -u \$USER"

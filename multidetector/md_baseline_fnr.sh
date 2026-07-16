#!/bin/bash
#PBS -N MD_BaselineFNR
#PBS -l select=1:ncpus=2:mem=16gb:scratch_local=2gb
#PBS -l walltime=02:00:00
#PBS -m abe
#
# Detector baseline error rates WITHOUT the drift monitor, for one detector.
# Reads the eval-profile paths recorded by md_eval.sh (profile_<label>.path)
# and reports, per dataset, how many spoof samples the detector itself calls
# bonafide at its own 0.5 decision threshold (deepfakes passing as real).
# No model inference, no GPU.
# Manual: qsub -v NAME=FF_MHFA_2019 md_baseline_fnr.sh

# No `set -u`: conda's MKL activation scripts reference unset vars.
set -eo pipefail

PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring}"
source "$PROJECT_DIR/multidetector/md_env.sh" "$NAME"

export XDG_CACHE_HOME="${SCRATCHDIR:-/tmp}/.cache"
mkdir -p "$XDG_CACHE_HOME"

source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

cd "$PROJECT_DIR"

TS="$(date +%d-%m_%H-%M-%S)"
# Bonafide-probability cutoff (default 0.5 = detector argmax decision).
BONAFIDE_THRESHOLD="${BONAFIDE_THRESHOLD:-0.5}"

read_profile() {  # echo the stored eval-profile path for a label, fail if missing
    local f="$ANALYSIS_DIR/profile_$1.path"
    [ -s "$f" ] || { echo "Missing eval profile for label '$1' ($f)" >&2; exit 1; }
    cat "$f"
}

P_2019EVAL="$(read_profile 2019eval)"
P_ASVSPOOF5="$(read_profile ASVspoof5)"
P_ITW="$(read_profile InTheWild)"

BASELINE_OUT="$ANALYSIS_DIR/detector_baseline_${TS}"
mkdir -p "$BASELINE_OUT"

echo "[$NAME] detector baseline (no monitor), threshold=$BONAFIDE_THRESHOLD"
echo "[$NAME]   2019eval=$P_2019EVAL  ASVspoof5=$P_ASVSPOOF5  ITW=$P_ITW"

python3 analysis/detector_baseline_fnr.py \
    --profiles "$P_2019EVAL" "$P_ASVSPOOF5" "$P_ITW" \
    --labels   2019eval ASVspoof5 InTheWild \
    --output_dir "$BASELINE_OUT" \
    --bonafide_threshold "$BONAFIDE_THRESHOLD"

echo "[$NAME] baseline done. Outputs under $BASELINE_OUT"

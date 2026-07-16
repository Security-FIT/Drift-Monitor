#!/bin/bash
#PBS -N Deepfake_Drift_Analysis
#PBS -l select=1:ncpus=4:mem=150gb:scratch_local=20gb
#PBS -l walltime=24:00:00
#PBS -m abe

# ---------------------------------------------------------------
# Path to the evaluation profile (.npz) to analyse.
# Either edit directly here, or pass via qsub -v:
#   qsub -v "EVAL_PROFILE=drift_analysis/.../eval_profile_FF_MHFA_pt.npz,METADATA_KEY=ASVspoof5" run_analyse_drift.sh
#
# METADATA_KEY options: ASVspoof2019LA_eval | ASVspoof2021DF | ASVspoof5 | (empty = skip per-attack analysis)
# ---------------------------------------------------------------
EVAL_PROFILE="${EVAL_PROFILE:-}"
METADATA_KEY="${METADATA_KEY:-}"

PROJECT_DIR="/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring"
export TORCH_HOME="/storage/brno2/home/xproke14/.cache/torch"
export XDG_CACHE_HOME="/storage/brno2/home/xproke14/.cache"

cd $PROJECT_DIR || { echo "Project dir not found"; exit 1; }

source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

if [ -z "$EVAL_PROFILE" ]; then
    echo "ERROR: EVAL_PROFILE is not set. Pass it via qsub -v or edit the script."
    exit 1
fi

CMD="python3 analysis/analyze_drift.py $EVAL_PROFILE"
if [ -n "$METADATA_KEY" ]; then
    CMD="$CMD --metadata_key $METADATA_KEY"
fi

echo "Running: $CMD"
$CMD

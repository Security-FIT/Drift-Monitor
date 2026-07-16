#!/bin/bash
#PBS -N MD_Analysis
#PBS -l select=1:ncpus=4:mem=64gb:scratch_local=5gb
#PBS -l walltime=48:00:00
#PBS -m abe
#
# Stages 3-6 — offline analysis for one detector (no model inference).
# Submitted by drive_detector.sh after all eval jobs finish. Reads the eval
# profile paths recorded by md_eval.sh (drift_analysis/<NAME>/profile_*.path).
# Manual: qsub -v NAME=FF_MHFA md_analysis.sh

# No `set -u`: conda's MKL activation scripts reference unset vars (MKL_INTERFACE_LAYER).
set -eo pipefail

# World-readable outputs (644 files / 755 dirs) so a collaborator can read the
# results via chmod o+x on the path — brno2 storage does not support POSIX ACLs.
umask 022

PROJECT_DIR="${PROJECT_DIR:-/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring}"
source "$PROJECT_DIR/multidetector/md_env.sh" "$NAME"

# Caches to scratch so plotting (matplotlib/umap) never writes to a full home.
export XDG_CACHE_HOME="${SCRATCHDIR:-/tmp}/.cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
mkdir -p "$MPLCONFIGDIR"

source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

cd "$PROJECT_DIR"

TS="$(date +%d-%m_%H-%M-%S)"
REF="${DRIFT_PROFILES_DIR%/}"
BONAFIDE_REF="$REF/reference_bonafide.npz"
SPOOF_REF="$REF/reference_spoof.npz"

# Optional covariance regularization / standardization for the Mahalanobis metric
# (per_cluster + bootstrap). COV_REG=none keeps the baseline. Examples:
#   qsub -v NAME=FF_AASIST_5,COV_REG=shrink:0.9 md_analysis.sh
#   qsub -v NAME=FF_AASIST_5,COV_REG=ridge:0.1,STANDARDIZE=1 md_analysis.sh
COV_REG="${COV_REG:-none}"
STD_FLAG=""
[ "${STANDARDIZE:-0}" = "1" ] && STD_FLAG="--standardize"
# Threshold derivation (percentile | gaussian | gamma | lognorm | skewnorm).
THRESHOLD_METHOD="${THRESHOLD_METHOD:-percentile}"
# Tag output dirs so regularized/alt-threshold runs don't overwrite the baseline.
REG_TAG="${COV_REG//:/-}"
[ -n "$STD_FLAG" ] && REG_TAG="${REG_TAG}-std"
[ "$THRESHOLD_METHOD" != "percentile" ] && REG_TAG="${REG_TAG}-${THRESHOLD_METHOD}"
echo "[$NAME] cov metric: cov_reg=$COV_REG standardize=${STANDARDIZE:-0} threshold=$THRESHOLD_METHOD (tag=$REG_TAG)"

read_profile() {  # echo the stored eval-profile path for a label, fail if missing
    local f="$ANALYSIS_DIR/profile_$1.path"
    [ -s "$f" ] || { echo "Missing eval profile for label '$1' ($f)" >&2; exit 1; }
    cat "$f"
}

P_2019EVAL="$(read_profile 2019eval)"
P_ASVSPOOF5="$(read_profile ASVspoof5)"
P_ITW="$(read_profile InTheWild)"

echo "[$NAME] analysis: refs=$REF  (in-domain = ${INDOMAIN_LABEL:-?})"
echo "[$NAME]   2019eval=$P_2019EVAL  ASVspoof5=$P_ASVSPOOF5  ITW=$P_ITW"

# --- Stage 3: per-cluster categorisation (all 3 datasets) ---
PERCLUSTER_OUT="$ANALYSIS_DIR/per_cluster_${REG_TAG}_${TS}"
mkdir -p "$PERCLUSTER_OUT"
python3 analysis/per_cluster_classification.py \
    --profiles    "$P_2019EVAL" "$P_ASVSPOOF5" "$P_ITW" \
    --labels      2019eval ASVspoof5 InTheWild \
    --bonafide_ref "$BONAFIDE_REF" \
    --spoof_ref    "$SPOOF_REF" \
    --output_dir   "$PERCLUSTER_OUT" \
    --percentile   95 \
    --cov_reg "$COV_REG" $STD_FLAG \
    --threshold_method "$THRESHOLD_METHOD" \
    --export_csv

# --- Stage 3b: schematic overlay figures (real d_b/d_s over the monitor zones) ---
# The detector's in-domain eval set is drawn as the dashed ghost; each OOD set is
# rendered as the focus (drift) cloud. Light CPU only — reuses the CSVs just
# exported by per_cluster in Stage 3.
if [ -n "${INDOMAIN_LABEL:-}" ]; then
    # AASIST has ill-conditioned covariance -> heavy Mahalanobis tails; cap the
    # axes tighter so a few extreme outliers don't collapse the bulk into a sliver.
    case "$NAME" in
        *AASIST*) AXP=95 ;;
        *)        AXP=99.5 ;;
    esac
    I_CSV="$PERCLUSTER_OUT/dist_${INDOMAIN_LABEL}.csv"
    for FOCUS in "${EVAL_LABELS[@]}"; do
        [ "$FOCUS" = "$INDOMAIN_LABEL" ] && continue
        F_CSV="$PERCLUSTER_OUT/dist_${FOCUS}.csv"
        if [ ! -f "$F_CSV" ] || [ ! -f "$I_CSV" ]; then
            echo "[$NAME] [skip overlay] missing CSV: $F_CSV or $I_CSV"
            continue
        fi
        echo "[$NAME] overlay: focus=$FOCUS  in-domain ghost=$INDOMAIN_LABEL"
        python3 analysis/plot_monitor_overlay.py \
            --csv          "$F_CSV" \
            --csv_indomain "$I_CSV" \
            --thresholds   "$PERCLUSTER_OUT/dist_thresholds.json" \
            --region_alpha 0.5 --no_contours --ghost_spoof --axis_percentile "$AXP" \
            --out          "$PERCLUSTER_OUT/overlay_${NAME}_${FOCUS}.pdf"
    done
fi

# Overlay-only mode: stop here (skip the heavier bootstrap / per-attack / simulator
# stages) when all we want is the overlay figures. qsub -v ...,OVERLAY_ONLY=1
if [ "${OVERLAY_ONLY:-0}" = "1" ]; then
    echo "[$NAME] OVERLAY_ONLY=1 — done after overlay figures."
    exit 0
fi

# --- Stage 4: per-attack drift<->EER (datasets with attack systems only; ITW has none) ---
PERATTACK_OUT="$ANALYSIS_DIR/per_attack_eer_${TS}"
mkdir -p "$PERATTACK_OUT"
python3 analysis/per_attack_eer_analysis.py \
    --profile_2019eval  "$P_2019EVAL" \
    --profile_ASVspoof5 "$P_ASVSPOOF5" \
    --ref_dir    "$REF" \
    --output_dir "$PERATTACK_OUT"

# --- Stage 5: bootstrap CI for AUROC / Mahalanobis / Wasserstein (all 3 datasets) ---
BOOTSTRAP_OUT="$ANALYSIS_DIR/bootstrap_ci_${REG_TAG}_${TS}"
mkdir -p "$BOOTSTRAP_OUT"
python3 analysis/bootstrap_ci_analysis.py \
    --profiles  "$P_2019EVAL" "$P_ASVSPOOF5" "$P_ITW" \
    --labels    2019eval ASVspoof5 InTheWild \
    --ref_dir   "$REF" \
    --output_dir "$BOOTSTRAP_OUT" \
    --n_bootstrap 1000 \
    --wass_subsample 5000 \
    --seed 42 \
    --cov_reg "$COV_REG" $STD_FLAG

# --- Stage 6: deployment trusted/alert simulator (reads stage-3 json) ---
PERCLUSTER_JSON="$PERCLUSTER_OUT/per_cluster_classification_results.json"
python3 analysis/drift_detector_simulator.py \
    --results      "$PERCLUSTER_JSON" \
    --setup_labels main \
    --output_dir   "$ANALYSIS_DIR"

echo "[$NAME] analysis done. Outputs under $ANALYSIS_DIR"

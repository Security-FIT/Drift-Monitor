#!/bin/bash
#PBS -N Deepfake_Generate_Drift_Reference
#PBS -l select=1:ncpus=4:ngpus=1:gpu_cap=sm_80:gpu_mem=40gb:mem=150gb:scratch_local=20gb
#PBS -l walltime=24:00:00
#PBS -m abe

# Directories
PROJECT_DIR="/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring"
# Model cache locations (avoid "Disk quota exceeded" on the home quota)
export TORCH_HOME="/storage/brno2/home/xproke14/.cache/torch"
export XDG_CACHE_HOME="/storage/brno2/home/xproke14/.cache"

# Environment setup
cd $PROJECT_DIR || { echo "Project dir not found"; exit 1; }

module load cuda
# Activate the conda environment via its full path (safest in batch jobs)
source /storage/brno2/home/xproke14/miniconda3/etc/profile.d/conda.sh
conda activate /storage/brno2/home/xproke14/miniconda3/envs/diff_detection

# Fix dynamic linking for torchaudio
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# Generate reference profiles from the detector's training set
python3 generate_drift_reference.py \
    --metacentrum \
    --extractor XLSR_300M \
    --dataset ASVspoof2019LADataset_single \
    --processor MHFA \
    --classifier FF \
    --checkpoint FF_MHFA.pt

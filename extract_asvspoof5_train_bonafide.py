"""
Run inference on the ASVspoof5 TRAIN set and save bonafide embeddings.

Output is consumed by combine_references.py to build a domain-robust
bonafide reference (combined with the existing ASVspoof2019 LA train reference).

Why a dedicated script (not generate_drift_reference.py):
  - get_drift_dataloaders hardcodes ASVspoof2019 LA as the source dataset
  - generate_drift_reference saves to reference_bonafide.npz (would overwrite)

This script:
  - Builds the standard model+trainer
  - Loads the FF_MHFA.pt checkpoint
  - Manually constructs the ASVspoof5 train DataLoader
  - Runs val_epoch to get embeddings + labels
  - Filters labels == 0 (bonafide)
  - Saves to drift_profiles/bonafide_embs_asvspoof5_train.npz

Usage (on Metacentrum):
    python extract_asvspoof5_train_bonafide.py \
        --metacentrum --extractor XLSR_300M --processor MHFA \
        --classifier FF --checkpoint FF_MHFA.pt
"""

import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))

from common import build_model
from config import local_config, metacentrum_config, sge_config
from datasets.ASVspoof5 import ASVspoof5Dataset_single
from datasets.utils import custom_single_batch_create
from parse_arguments import parse_args


DRIFT_PROFILES_DIR = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles"


def main() -> None:
    args = parse_args()

    if args.sge:
        config = sge_config
    elif args.metacentrum:
        config = metacentrum_config
    else:
        config = local_config

    # Build model + trainer (same pipeline as eval.py)
    model, trainer = build_model(args)
    print(f"Trainer: {type(trainer).__name__}")

    if not args.checkpoint:
        raise ValueError("--checkpoint is required.")
    trainer.load_model(args.checkpoint)
    trainer.model.eval()

    # Manually construct the ASVspoof5 TRAIN dataset + dataloader
    dataset_config = config["asvspoof5"]
    root_dir = config["data_dir"] + dataset_config["train_subdir"]
    protocol = dataset_config["train_protocol"]
    print(f"Loading ASVspoof5 train set:\n  root_dir={root_dir}\n  protocol={protocol}")

    train_dataset = ASVspoof5Dataset_single(
        root_dir=root_dir,
        protocol_file_name=protocol,
        variant="train",
        augment=False,  # augment=False is critical — reference must represent clean distribution
    )
    print(f"ASVspoof5 train set: {len(train_dataset)} samples")

    n_bonafide_protocol = int((train_dataset.get_labels() == 0).sum())
    n_spoof_protocol    = int((train_dataset.get_labels() == 1).sum())
    print(f"  Bonafide (from protocol): {n_bonafide_protocol}")
    print(f"  Spoof    (from protocol): {n_spoof_protocol}")

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        collate_fn=custom_single_batch_create,
        shuffle=False,
    )

    # Run inference
    print("Running inference (val_epoch)...")
    with torch.no_grad():
        _, labels, _, _, file_names, embs, _ = trainer.val_epoch(train_dataloader, save_scores=False)

    labels_arr = np.array(labels)
    file_names_arr = np.array(file_names)
    embs_arr = np.array(embs)
    print(f"Total samples processed: {len(labels_arr)}")
    print(f"  Bonafide (label==0): {int((labels_arr == 0).sum())}")
    print(f"  Spoof    (label==1): {int((labels_arr == 1).sum())}")

    # Filter bonafide only
    bonafide_mask = labels_arr == 0
    bonafide_embs = embs_arr[bonafide_mask]
    bonafide_files = file_names_arr[bonafide_mask]

    if len(bonafide_embs) == 0:
        print("[ERROR] No bonafide samples found in ASVspoof5 train set!")
        sys.exit(1)

    os.makedirs(DRIFT_PROFILES_DIR, exist_ok=True)
    output_path = os.path.join(DRIFT_PROFILES_DIR, "bonafide_embs_asvspoof5_train.npz")
    np.savez(
        output_path,
        embs=bonafide_embs,
        file_names=bonafide_files,
        source="ASVspoof5_train",
    )
    print(f"\nSaved {len(bonafide_embs)} bonafide embeddings to: {output_path}")
    print(f"Embedding shape: {bonafide_embs.shape}")


if __name__ == "__main__":
    main()

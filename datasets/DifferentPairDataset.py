#!/usr/bin/env python3

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchaudio import load # type: ignore
import random
import torch.nn.functional as F

def pair_collate_fn(batch):
    ids = []
    real_wfs = []
    test_wfs = []
    labels = []
    metas_real = []
    metas_test = []

    # Find max length across both real and test waveforms in this batch
    max_len = max(
        max(real_wf.shape[-1], test_wf.shape[-1])
        for _, real_wf, test_wf, _, _, _ in batch
    )

    for id_, real_wf, test_wf, label, meta_real, meta_test in batch:
        # Pad both real and test waveforms to max_len
        real_padded = F.pad(real_wf, (0, max_len - real_wf.shape[-1]))
        test_padded = F.pad(test_wf, (0, max_len - test_wf.shape[-1]))

        real_wfs.append(real_padded)
        test_wfs.append(test_padded)
        ids.append(id_)
        labels.append(label)
        metas_real.append(meta_real)
        metas_test.append(meta_test)

    real_wfs = torch.stack(real_wfs, dim=0)
    test_wfs = torch.stack(test_wfs, dim=0)
    labels = torch.tensor(labels)

    return ids, real_wfs, test_wfs, labels, metas_real, metas_test



class DifferentPairDataset(Dataset):
    def __init__(self, seed: int = 42):
        self.root = "/storage/brno2/home/xproke14/BP/processed_pair_dataset/"
        # self.root = "/storage/brno2/home/xproke14/BP/merged_pair_dataset_test/"
        # self.root = "/storage/brno2/home/xproke14/BP/pair_dataset/merged_dataset2/"        
        
        self.df = pd.read_csv(f"{self.root}metadata.csv", sep=",")

        # Separate real and fake samples
        self.real_df = self.df[self.df["tool"] == "bonafide"]
        self.fake_df = self.df[self.df["tool"] != "bonafide"]

        # Build speaker to real utterance mapping
        self.speaker_to_real_files = {}
        for _, row in self.real_df.iterrows():
            speaker_id = row["speaker_id"]
            if speaker_id not in self.speaker_to_real_files:
                self.speaker_to_real_files[speaker_id] = []
            self.speaker_to_real_files[speaker_id].append(row["id"])

        random.seed(seed)  # for reproducibility

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        if row["tool"] != "bonafide":
            # Fake sample: use a different-content real utterance from the same speaker
            speaker_id = row["speaker_id"]
            fake_id = row["id"]

            real_candidates = self.speaker_to_real_files.get(speaker_id, [])
            real_candidates = [fid for fid in real_candidates if fid != row["reference_id"]]

            if not real_candidates:
                # fallback to reference_id if no other found
                real1_id = row["reference_id"]
            else:
                real1_id = random.choice(real_candidates)

            real_path = self.root + "real/" + real1_id
            fake_path = self.root + "fake/" + fake_id

            real_wf, _ = load(real_path)
            fake_wf, _ = load(fake_path)

            real_wf = real_wf.squeeze(0)
            fake_wf = fake_wf.squeeze(0)

            label = 1  # real-fake (different content)

            # metadata
            meta_real = self.df[self.df["id"] == real1_id].iloc[0]
            meta_test = row
        else:
            # Real sample: this utterance is the one being tested (real2)
            speaker_id = row["speaker_id"]
            real2_id = row["id"]
            real_files = self.speaker_to_real_files.get(speaker_id, [])

            if len(real_files) < 2:
                # Not enough real samples to create a pair, fallback to same file
                real1_id = real2_id
            else:
                real_candidates = [fid for fid in real_files if fid != real2_id]
                real1_id = random.choice(real_candidates)

            real1_path = self.root + "real/" + real1_id
            real2_path = self.root + "real/" + real2_id

            real1_wf, _ = load(real1_path)
            real2_wf, _ = load(real2_path)

            real1_wf = real1_wf.squeeze(0)
            real2_wf = real2_wf.squeeze(0)

            real_wf = real1_wf
            fake_wf = real2_wf  # tested utterance (real2)

            label = 0  # real-real

            # metadata
            meta_real = self.df[self.df["id"] == real1_id].iloc[0]
            meta_test = row


        # Collect metadata
        meta_real_dict = {
            "id": meta_real["id"],
            "speaker_id": meta_real["speaker_id"],
            "language": meta_real["language"],
            "gender": meta_real["gender"],
            "tool": meta_real["tool"],
            "duration": meta_real["duration"],
        }
        meta_test_dict = {
            "id": meta_test["id"],
            "speaker_id": meta_test["speaker_id"],
            "language": meta_test["language"],
            "gender": meta_test["gender"],
            "tool": meta_test["tool"],
            "duration": meta_test["duration"],
        }

        # Use original id for naming
        id_name = row["id"]

        return id_name, real_wf, fake_wf, label, meta_real_dict, meta_test_dict


different_pair_dataset = DifferentPairDataset(seed=42)
different_pair_dataloader = DataLoader(
    different_pair_dataset,
    batch_size=6,
    shuffle=False,
    collate_fn=pair_collate_fn,
)


if __name__ == "__main__":
    for i, data in enumerate(different_pair_dataloader):
        print(data)
        if i == 10:
            break

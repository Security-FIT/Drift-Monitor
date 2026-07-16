#!/usr/bin/env python3

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchaudio import load # type: ignore
import random

def custom_collate_fn(batch):
    wf_list = []
    id_list = []
    speaker_id_list = []
    language_list = []
    gender_list = []
    tool_list = []
    duration_list = []
    reference_id_list = []
    reference_key_list = []

    for sample in batch:
        wf, id_, speaker_id, language, gender, tool, duration, reference_id, reference_key = sample
        wf_list.append(wf)
        id_list.append(id_)
        speaker_id_list.append(speaker_id)
        language_list.append(language)
        gender_list.append(gender)
        tool_list.append(tool)
        duration_list.append(duration)
        reference_id_list.append(reference_id)
        reference_key_list.append(reference_key)

    wf_batch = torch.stack(wf_list, dim=0)

    return wf_batch, id_list, speaker_id_list, language_list, gender_list, tool_list, duration_list, reference_id_list, reference_key_list


class MLDFDataset(Dataset):
    def __init__(self):
        #self.root = "/storage/brno2/home/xproke14/BP/processed_pair_dataset/"
        self.root = "/storage/brno2/home/xproke14/BP/merged_pair_dataset_test/"
        self.df = pd.read_csv(f"{self.root}metadata.csv", sep=",")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        if row["tool"] == "bonafide":
            wf, sr = load(self.root + "real/" + row["id"])
        else:
            wf, sr = load(self.root + "fake/" + row["id"])
        # returns waveform, name (id), speaker_id, language, gender, tool (bonafide or name of synthesizer), duration, reference_id, reference_key
        return wf.squeeze(), row["id"], row["speaker_id"], row["language"], row["gender"], row["tool"], row["duration"], row["reference_id"], row["reference_key"]


mldf_dataset = MLDFDataset()
mldf_dataloader = DataLoader(mldf_dataset, batch_size=64, shuffle=False, collate_fn=custom_collate_fn)

if __name__ == "__main__":
    for i, data in enumerate(mldf_dataloader):
        print(data)
        if i == 10:
            break

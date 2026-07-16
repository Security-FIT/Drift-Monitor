import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchaudio import load  # type: ignore
import torch.nn.functional as F

def single_input_collate_fn(batch):
    ids = []
    waveforms = []
    labels = []
    metadata = []

    max_len = max(wf.shape[-1] for _, wf, _, _ in batch)

    for id_, wf, label, meta in batch:
        # Pad waveform to max length in batch
        padded_wf = F.pad(wf, (0, max_len - wf.shape[-1]))
        waveforms.append(padded_wf)

        ids.append(id_)
        labels.append(label)
        metadata.append(meta)

    waveforms = torch.stack(waveforms, dim=0)
    labels = torch.tensor(labels)

    return ids, waveforms, labels, metadata

class SingleInputDataset(Dataset):
    def __init__(self):
        self.root = "/storage/brno2/home/xproke14/BP/processed_pair_dataset/"
        # self.root = "/storage/brno2/home/xproke14/BP/merged_pair_dataset_test/"
        # self.root = "/storage/brno2/home/xproke14/BP/pair_dataset/merged_dataset3/"

        self.df = pd.read_csv(f"{self.root}metadata.csv", sep=",")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Load waveform
        if row["tool"] == "bonafide":
            wav_path = self.root + "real/" + row["id"]
            label = 0
        else:
            wav_path = self.root + "fake/" + row["id"]
            label = 1

        wf, _ = load(wav_path)
        wf = wf.squeeze(0)

        metadata = {
            "id": row["id"],
            "speaker_id": row["speaker_id"],
            "language": row["language"],
            "gender": row["gender"],
            "tool": row["tool"],
            "duration": row["duration"],
            "reference_id": row["reference_id"],
            "reference_key": row["reference_key"],
            "text": row["text"] if "text" in row else None,
        }

        return row["id"], wf, label, metadata

single_input_dataset = SingleInputDataset()
single_input_dataloader = DataLoader(
    single_input_dataset,
    batch_size=12,
    shuffle=False,
    collate_fn=single_input_collate_fn,
)

if __name__ == "__main__":
    for i, data in enumerate(single_input_dataloader):
        print(data)
        if i == 10:
            break
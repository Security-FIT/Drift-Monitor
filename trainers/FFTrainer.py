import os
import torch
from tqdm import tqdm
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

from classifiers.single_input.FF import FF
from trainers.BaseFFTrainer import BaseFFTrainer


class FFTrainer(BaseFFTrainer):
    def __init__(
        self, model: FF, device="cuda" if torch.cuda.is_available() else "cpu"
    ):
        super().__init__(model, device)

    def train_epoch(self, train_dataloader) -> tuple[list[float], list[float]]:
        """
        Train the model on the given dataloader for one epoch
        Uses the optimizer and loss function defined in the constructor

        param train_dataloader: Dataloader loading the training data
        return: Tuple(lists of accuracies, list of losses)
        """
        # For accuracy computation in the epoch
        losses = []
        accuracies = []

        # Training loop
        for _, wf, label in tqdm(train_dataloader):

            wf = wf.to(self.device)
            label = label.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            logits, probs = self.model(wf)

            # Loss and backpropagation
            loss = self.lossfn(logits, label.long())
            loss.backward()
            self.optimizer.step()

            # Compute accuracy
            predicted = torch.argmax(probs, 1)
            correct = (predicted == label).sum().item()
            accuracy = correct / len(label)

            losses.append(loss.item())
            accuracies.append(accuracy)

        return accuracies, losses

    # def val_epoch(
    #     self, val_dataloader, save_scores=False
    # ): #-> tuple[list[float], list[float], list[float], list[int], list[str]]:
    #     losses = []
    #     labels = []
    #     tools = []
    #     genders = []
    #     scores = []
    #     logits_list = []
    #     predictions = []
    #     file_names = []

    #     for file_name, wf, tool, gender in tqdm(val_dataloader):
    #         wf = wf.to(self.device)
    #         label = torch.tensor(
    #             [0 if t == "bonafide" else 1 for t in tool], device=self.device)
    #         label = label.to(self.device)

    #         logits, probs = self.model(wf)
    #         if any(torch.isnan(label)):
    #             loss = np.inf
    #         else:
    #             loss = self.lossfn(logits, label.long()).item()

    #         predictions.extend(torch.argmax(probs, 1).tolist())

    #         if save_scores:
    #             file_names.extend(file_name)
    #             tools.extend(list(tool))
    #             genders.extend(list(gender))
    #         losses.append(loss)
    #         labels.extend(label.tolist())
    #         scores.extend(probs[:, 0].tolist())
    #         logits_list.extend(logits[:, 0].tolist())

    #     return file_names, tools, genders, logits_list

    def val_epoch(
        self, val_dataloader, save_scores=False
    ) -> tuple[list[float], list[float], list[float], list[int], list[str]]:
        losses = []
        labels = []
        scores = []
        predictions = []
        file_names = []

        all_embeddings = []
        all_logits = []

        for batch in tqdm(val_dataloader):
            if len(batch) == 3:
                file_name, input_tensor, label = batch
            else:
                raise ValueError("Unexpected batch format. Expecting 4 items (id, waveform, label).")

            input_tensor = input_tensor.to(self.device)
            label = label.to(self.device)

            logits, probs, emb = self.model(input_tensor)  # assumes model(input) in single input mode

            all_embeddings.append(emb.cpu())
            all_logits.append(logits.cpu())

            loss = self.lossfn(logits, label.long())

            batch_predictions = torch.argmax(probs, dim=1).tolist()
            batch_labels = label.tolist()
            batch_scores = probs[:, 0].tolist()  # score for class 0 (bonafide)

            losses.append(loss.item())
            predictions.extend(batch_predictions)
            labels.extend(batch_labels)
            scores.extend(batch_scores)
            file_names.extend(file_name)
        
        embeddings = torch.cat(all_embeddings, dim=0).numpy()
        logits = torch.cat(all_logits, dim=0).numpy()

        return losses, labels, scores, predictions, file_names, embeddings, logits

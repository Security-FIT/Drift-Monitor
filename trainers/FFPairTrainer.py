import torch
from tqdm import tqdm
import pandas as pd
from datetime import datetime
import os

from classifiers.differential.FFConcat import FFConcatBase
from classifiers.differential.FFDiff import FFDiffBase
from trainers.BaseFFTrainer import BaseFFTrainer


class FFPairTrainer(BaseFFTrainer):
    def __init__(
        self,
        model: FFDiffBase | FFConcatBase,
        device="cuda" if torch.cuda.is_available() else "cpu",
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
        for _, gt, test, label in tqdm(train_dataloader):
            gt = gt.to(self.device)
            test = test.to(self.device)
            label = label.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            logits, probs = self.model(gt, test)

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

    # Pair same content input
    def val_epoch(
        self, val_dataloader, save_scores=False
    ) -> tuple[list[float], list[float], list[float], list[int], list[str]]:
        losses = []
        labels = []
        scores = []
        predictions = []
        file_names = []

        results_log = []

        # RESULTS_DIR = "/storage/brno2/home/xproke14/BP/Detection_results/"
        RESULTS_DIR = "/storage/brno2/home/xproke14/BP/Detection_results/processed_pair_dataset/"
        # SCENARIO = "same_pair"
        SCENARIO = "different_pair"

        backup_path = f"{RESULTS_DIR}backup_{type(self.model).__name__}_{type(self.model.feature_processor).__name__}_{SCENARIO}_results.csv"

        skipped_ids = set()
        if os.path.exists(backup_path):
            print("[Resume] Loading previously evaluated pair_ids from backup...")
            prev = pd.read_csv(backup_path)
            skipped_ids = set(prev["id"].tolist())


        for batch in tqdm(val_dataloader):
            if len(batch) == 6:
                file_name, gt, test, label, meta_real, meta_test = batch
            else:
                raise ValueError("Unexpected batch format. Expecting 6 items (id, real, test, label, meta_real, meta_test).")

            # Skip batch if already processed
            if all(f in skipped_ids for f in file_name):
                continue


            gt = gt.to(self.device)
            test = test.to(self.device)
            label = label.to(self.device)

            logits, probs = self.model(gt, test)
            loss = self.lossfn(logits, label.long())

            batch_predictions = torch.argmax(probs, 1).tolist()
            batch_labels = label.tolist()
            batch_scores = probs[:, 0].tolist()  # Probability that sample is real

            losses.append(loss.item())
            predictions.extend(batch_predictions)
            labels.extend(batch_labels)
            scores.extend(batch_scores)
            file_names.extend(file_name)

            for i in range(len(file_name)):
                if file_name[i] in skipped_ids:
                    continue  # skip individual already-processed sample
                results_log.append({
                    "id": file_name[i],
                    "label": batch_labels[i],
                    "prediction": batch_predictions[i],
                    "score_real": batch_scores[i],
                    # metadata: real
                    "real_id": meta_real[i]["id"],
                    "real_speaker": meta_real[i]["speaker_id"],
                    "real_language": meta_real[i]["language"],
                    "real_gender": meta_real[i]["gender"],
                    "real_tool": meta_real[i]["tool"],
                    "real_duration": meta_real[i]["duration"],
                    # metadata: test
                    "test_id": meta_test[i]["id"],
                    "test_speaker": meta_test[i]["speaker_id"],
                    "test_language": meta_test[i]["language"],
                    "test_gender": meta_test[i]["gender"],
                    "test_tool": meta_test[i]["tool"],
                    "test_duration": meta_test[i]["duration"],
                })
            # Write every 500 samples
            if len(results_log) % 500 == 0:
                backup_df = pd.DataFrame(results_log[-500:])  # only last 500
                backup_df.to_csv(backup_path, index=False, mode="a", header=not os.path.exists(backup_path))
                print(f"[Backup] Appended 500 rows to {backup_path}")

        # Save results to CSV if requested
        if results_log:        
            now = datetime.now()
            formatted_time = now.strftime("%d_%m-%H")
            results_path = f"{RESULTS_DIR}{type(self.model).__name__}_{type(self.model.feature_processor).__name__}_{SCENARIO}_results_{formatted_time}.csv"
            results_df = pd.DataFrame(results_log)
            results_df.to_csv(results_path, index=False)

            if os.path.exists(backup_path):
                backup_df = pd.read_csv(backup_path)
                existing_ids = set(results_df["id"].tolist())
                missing_rows = backup_df[~backup_df["id"].isin(existing_ids)]

                if not missing_rows.empty:
                    print(f"[Merge] Adding {len(missing_rows)} rows from backup into final CSV...")
                    results_df = pd.concat([results_df, missing_rows], ignore_index=True)
                    results_df.to_csv(results_path, index=False)
                else:
                    print("[Merge] No missing rows from backup.")
                
                # Delete backup after successful merge
                try:
                    os.remove(backup_path)
                    print(f"[Cleanup] Removed backup file: {backup_path}")
                except Exception as e:
                    print(f"[Warning] Could not remove backup file: {e}")
                

        return losses, labels, scores, predictions, file_names

    # Single input
    # def val_epoch(
    #     self, val_dataloader, save_scores=False
    # ) -> tuple[list[float], list[float], list[float], list[int], list[str]]:
    #     losses = []
    #     labels = []
    #     scores = []
    #     predictions = []
    #     file_names = []

    #     results_log = []

    #     for batch in tqdm(val_dataloader):
    #         if len(batch) == 4:
    #             file_name, input_tensor, label, metadata = batch
    #         else:
    #             raise ValueError("Unexpected batch format. Expecting 4 items (id, waveform, label, metadata).")

    #         input_tensor = input_tensor.to(self.device)
    #         label = label.to(self.device)

    #         logits, probs = self.model(input_tensor)  # assumes model(input) in single input mode
    #         loss = self.lossfn(logits, label.long())

    #         batch_predictions = torch.argmax(probs, dim=1).tolist()
    #         batch_labels = label.tolist()
    #         batch_scores = probs[:, 0].tolist()  # score for class 0 (bonafide)

    #         losses.append(loss.item())
    #         predictions.extend(batch_predictions)
    #         labels.extend(batch_labels)
    #         scores.extend(batch_scores)
    #         file_names.extend(file_name)

    #         for i in range(len(file_name)):
    #             results_log.append({
    #                 "id": file_name[i],
    #                 "label": batch_labels[i],
    #                 "prediction": batch_predictions[i],
    #                 "score_real": batch_scores[i],
    #                 **metadata[i],  # expand original metadata fields
    #             })
    #         for i in range(len(file_name)):
    #             meta = metadata[i]
    #             results_log.append({
    #                 "id": file_name[i],
    #                 "label": batch_labels[i],
    #                 "prediction": batch_predictions[i],
    #                 "score_real": batch_scores[i],
    #                 "speaker_id": meta["speaker_id"],
    #                 "language": meta["language"],
    #                 "gender": meta["gender"],
    #                 "tool": meta["tool"],
    #                 "duration": meta["duration"],
    #             })

    #     # Save results to CSV if requested
    #     if results_log:        
    #         RESULTS_DIR = "/storage/brno2/home/xproke14/BP/Detection_results/"
    #         #RESULTS_DIR = "/storage/brno2/home/xproke14/BP/Detection_results/processed_pair_dataset/"
    #         now = datetime.now()
    #         formatted_time = now.strftime("%d_%m-%H")
    #         results_path = f"{RESULTS_DIR}diff_single_input_results_{formatted_time}.csv"
    #         results_df = pd.DataFrame(results_log)
    #         results_df.to_csv(results_path, index=False)

    #     return losses, labels, scores, predictions, file_names


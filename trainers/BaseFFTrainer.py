import os
import math
from datetime import datetime
import torch
from torch.nn import CrossEntropyLoss
from matplotlib import pyplot as plt
import numpy as np

import pandas as pd
from sklearn.manifold import TSNE
import umap

from trainers.BaseTrainer import BaseTrainer
from trainers.DriftMonitor import DriftMonitor


class BaseFFTrainer(BaseTrainer):
    def __init__(self, model, device="cuda" if torch.cuda.is_available() else "cpu"):
        super().__init__(model, device)

        # Mabye TODO??? Add class weights for the loss function - maybe not necessary since we have weighted sampler
        self.lossfn = CrossEntropyLoss()  # Should also try with BCELoss
        self.optimizer = torch.optim.Adam(
            model.parameters()
        )  # Can play with lr and weight_decay for regularization
        self.device = device

        self.model = model.to(device)

        # A statistics tracker dict for the training and validation losses, accuracies and EERs
        self.statistics = {
            "train_losses": [],
            "train_accuracies": [],
            "val_losses": [],
            "val_accuracies": [],
            "val_eers": [],
        }

        # Per-detector namespacing: the multi-detector protocol sets
        # DRIFT_PROFILES_DIR to drift_profiles/<detector>/ so each detector's
        # references and eval outputs never collide. Default keeps the original
        # single-detector behaviour.
        self.drift_profiles_dir = os.environ.get(
            "DRIFT_PROFILES_DIR",
            "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_profiles/",
        )

    def train(self, train_dataloader, val_dataloader, numepochs=20, start_epoch=1):
        """
        Common training loop

        Train the model on the given dataloader for the given number of epochs
        Uses the optimizer and loss function defined in the constructor

        param train_dataloader: Dataloader loading the training data
        param val_dataloader: Dataloader loading the validation/dev data
        param numepochs: Number of epochs to train for
        param start_epoch: Epoch to start from (1-indexed)
        """
        for epoch in range(start_epoch, start_epoch + numepochs):  # 1-indexed epochs
            print(f"Starting epoch {epoch} with {len(train_dataloader)} batches")

            self.model.train()  # Set model to training mode

            accuracies, losses = self.train_epoch(train_dataloader)

            # Save epoch statistics
            epoch_accuracy = np.mean(accuracies)
            epoch_loss = np.mean(losses)
            print(
                f"Epoch {epoch} finished,",
                f"training loss: {np.mean(losses)},",
                f"training accuracy: {np.mean(accuracies)}",
            )

            self.statistics["train_losses"].append(epoch_loss)
            self.statistics["train_accuracies"].append(epoch_accuracy)

            # Every epoch
            # plot losses and accuracy and save the model
            # validate on the validation set (incl. computing EER)
            # self._plot_loss_accuracy(
            #     self.statistics["train_losses"],
            #     self.statistics["train_accuracies"],
            #     f"Training epoch {epoch}",
            # )
            self.save_model(f"./{type(self.model).__name__}_{epoch}.pt")

            # Validation
            epochs_to_val = 1
            if epoch % epochs_to_val == 0:
                val_loss, val_accuracy, eer, *_ = self.val(val_dataloader)
                print(f"Validation loss: {val_loss}, validation accuracy: {val_accuracy*100}%")
                print(f"Validation EER: " + "None" if eer == None else f"{eer*100}%")
                self.statistics["val_losses"].append(val_loss)
                self.statistics["val_accuracies"].append(val_accuracy)
                self.statistics["val_eers"].append(eer)

            # TODO: Enable early stopping based on validation accuracy/loss/EER

        # self._plot_loss_accuracy(
        #     self.statistics["val_losses"], self.statistics["val_accuracies"], "Validation"
        # )
        # self._plot_eer(self.statistics["val_eers"], "Validation")

    def train_epoch(self, train_dataloader) -> tuple[list[float], list[float]]:
        """
        Train the model for one epoch on the given dataloader

        return: Tuple(list of accuracies, list of losses)
        """
        raise NotImplementedError("Child classes should implement the train_epoch method")

    def val(
        self, val_dataloader, save_scores=False, plot_det=False, subtitle=""
    ) -> tuple[float, float, float | None]:
        """
        Common validation loop

        Validate the model on the given dataloader and return the loss, accuracy and EER

        param val_dataloader: Dataloader loading the validation/dev data

        return: Tuple(loss, accuracy, EER)
        """

        self.model.eval()  # Set model to evaluation mode

        with torch.no_grad():
            # file_names, tools, genders, logits = self.val_epoch(val_dataloader, save_scores)
            losses, labels, scores, predictions, file_names, embs, logits = self.val_epoch(val_dataloader, save_scores) # Previous version
            # losses, labels, scores, predictions, file_names, embedings = self.val_epoch(val_dataloader, save_scores)

            # print(f"File names: {file_names}")
            # print(f"Tools: {tools}")
            # print(f"Genders: {genders}")
            # print(f"Logits: {logits}")

            # if save_scores:
            #     with open(f"./{type(self.model).__name__}_{subtitle}_scores.txt", "w") as f:
            #         f.write("name,tool,gender,output")
            #         for file_name, tool, gender, logit in zip(file_names, tools, genders, logits):
            #             f.write(f"{file_name},{tool},{gender},{logit}\n")

            val_loss = np.mean(losses).astype(float)
            val_accuracy = np.mean(np.array(labels) == np.array(predictions))
            # Skip EER calculation if any of the labels is None or all labels are the same
            if None in labels or any(map(lambda x: math.isnan(x), labels)):
                print("Skipping EER calculation due to missing labels")
                eer = None
            elif len(set(labels)) == 1:
                print("Skipping EER calculation due to all labels being the same")
                eer = None
            else:
                eer = self.calculate_EER(labels, scores, plot_det=plot_det, det_subtitle=subtitle)

            return val_loss, val_accuracy, eer, embs, logits, labels, file_names
            return 0, 0, 0

    def val_epoch(
        self, val_dataloader, save_scores=False
    ): #-> tuple[list[float], list[float], list[float], list[int], list[str]]:
        """
        Validate the model for one epoch on the given dataloader

        return: Tuple(list of losses, list of labels, list of scores, list of predictions, list of file names)
        """
        raise NotImplementedError("Child classes should implement the val_epoch method")

    def eval(self, eval_dataloader, subtitle: str = "", metadata_key: str = ""):
        """
        Evaluate the model and run drift analysis against all available reference profiles.
        All outputs (metrics, CSVs, plots) are saved into one shared session directory.
        A summary JSON is written at the end of the run.

        param eval_dataloader: DataLoader for the test dataset
        param subtitle:        Short label for this run (used in file names and titles)
        param metadata_key:    Key into drift_config.METADATA_PATHS for per-attack analysis
                               (e.g. "ASVspoof5"). Leave empty to skip per-attack analysis.
        """
        import json

        eval_loss, eval_accuracy, eer, embs, logits, labels, file_names = self.val(
            eval_dataloader, save_scores=True, plot_det=True, subtitle=subtitle
        )
        print(f"Eval loss: {eval_loss}, eval accuracy: {eval_accuracy*100}%")
        print(f"Eval EER: {eer*100 if eer else None}%")

        labels_arr = np.array(labels)
        fake_mask = labels_arr == 1

        # One shared session directory for all reference modes in this eval run
        timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")
        safe_subtitle = subtitle.replace("/", "_").replace(".", "_")
        safe_dataset = f"_{metadata_key}" if metadata_key else ""
        session_dir = os.path.join(
            self.drift_profiles_dir.replace("drift_profiles", "drift_analysis"),
            f"{timestamp}_{safe_subtitle}{safe_dataset}",
        )
        os.makedirs(session_dir, exist_ok=True)

        summary: dict = {
            "timestamp": timestamp,
            "subtitle":  subtitle,
            "dataset":   metadata_key,
            "eval_loss": float(eval_loss),
            "eval_accuracy": float(eval_accuracy),
            "eval_eer": float(eer) if eer is not None else None,
            "n_samples": int(len(labels)),
            "n_spoof":   int(fake_mask.sum()),
            "drift_analysis": {},
        }

        # Save eval profile once — data is reference-mode-independent
        profile_path = os.path.join(session_dir, f"eval_profile_{safe_subtitle}.npz")
        profile_arrays: dict = {
            "embs":       embs,
            "file_names": np.array(file_names),
            "labels":     labels_arr,
        }
        if logits is not None:
            profile_arrays["logits"] = logits
        np.savez(profile_path, **profile_arrays)
        print(f"Eval profile saved: {profile_path}")

        ref_modes = ["bonafide", "spoof", "all"]
        for mode in ref_modes:
            ref_path = os.path.join(self.drift_profiles_dir, f"reference_{mode}.npz")
            if not os.path.exists(ref_path):
                print(f"\n[WARNING] Reference '{mode}' not found — skipping. Run generate_drift_reference first.")
                continue

            monitor = DriftMonitor(ref_path, session_dir=session_dir)

            if not fake_mask.any():
                print(f"\n[NOTICE] No spoofed samples — skipping drift for mode '{mode}'.")
                continue

            fake_embs       = embs[fake_mask]
            fake_logits     = logits[fake_mask]
            fake_file_names = np.array(file_names)[fake_mask]

            w_drift    = monitor.get_wasserstein_drift(fake_embs)
            m_drift    = monitor.get_mahalanobis_drift(fake_embs)
            energy_val = monitor.get_energy_score(fake_logits)

            print(f"\n--- [DRIFT: {subtitle} | ref={mode}] ---")
            print(f"Wasserstein:           {w_drift:.6f}")
            print(f"Mahalanobis (mean):    {m_drift:.4f}")
            print(f"Energy score (mean):   {energy_val:.4f}")

            mode_summary: dict = {
                "wasserstein":    w_drift,
                "mahalanobis":    m_drift,
                "energy":         energy_val,
            }

            # Bonafide-vs-spoof AUROC: does drift score separate genuine from fake speech?
            # Uses all eval samples (bonafide + spoof). Only computable when both classes present.
            if len(set(labels_arr.tolist())) == 2:
                from sklearn.metrics import roc_auc_score
                all_mahal  = monitor.get_mahalanobis_per_sample(embs)
                all_energy = monitor.get_energy_per_sample(logits)
                auroc_mahal_bvs  = float(roc_auc_score(labels_arr, all_mahal))
                auroc_energy_bvs = float(roc_auc_score(labels_arr, all_energy))
                mode_summary["auroc_bonafide_vs_spoof_mahalanobis"] = auroc_mahal_bvs
                mode_summary["auroc_bonafide_vs_spoof_energy"]       = auroc_energy_bvs
                print(f"AUROC bonafide vs spoof (Mahalanobis): {auroc_mahal_bvs:.4f}")
                print(f"AUROC bonafide vs spoof (Energy):      {auroc_energy_bvs:.4f}")
            else:
                print("[NOTICE] Only one class in eval set — skipping bonafide-vs-spoof AUROC.")

            monitor.visualize_drift_tsne(fake_embs, subtitle=f"{safe_subtitle}_{mode}")
            monitor.visualize_drift_umap(fake_embs, subtitle=f"{safe_subtitle}_{mode}")

            if metadata_key:
                from drift_config import KNOWN_ATTACK_IDS
                _, auroc_results = monitor.analyze_per_attack(
                    eval_embs=fake_embs,
                    eval_logits=fake_logits,
                    file_names=fake_file_names,
                    metadata_key=metadata_key,
                    known_attack_ids=KNOWN_ATTACK_IDS,
                )
                mode_summary.update(auroc_results)

            summary["drift_analysis"][mode] = mode_summary

        # Save summary JSON
        summary_path = os.path.join(session_dir, "summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nSummary saved: {summary_path}")

    def generate_drift_reference(self, ref_dataloader) -> None:
        """
        Generates three reference embedding profiles for drift monitoring:
          - reference_bonafide.npz  : bonafide samples only
          - reference_spoof.npz     : known spoof samples only
          - reference_all.npz       : full training set (bonafide + spoof)

        Each .npz contains: embs, file_names, mean, precision, mode.
        Uses LedoitWolf covariance (stable for high-dimensional embeddings).
        """
        from sklearn.covariance import LedoitWolf
        from drift_config import METADATA_PATHS

        self.model.eval()
        os.makedirs(self.drift_profiles_dir, exist_ok=True)

        with torch.no_grad():
            _, labels, _, _, file_names, embs, _ = self.val_epoch(ref_dataloader, save_scores=False)

        labels_arr = np.array(labels)
        file_names_arr = np.array(file_names)

        masks = {
            "bonafide": labels_arr == 0,
            "spoof":    labels_arr == 1,
            "all":      np.ones(len(labels_arr), dtype=bool),
        }

        for mode, mask in masks.items():
            ref_embs = embs[mask]
            ref_files = file_names_arr[mask]

            if len(ref_embs) == 0:
                print(f"[WARNING] No samples for mode '{mode}' — skipping.")
                continue

            mean = np.mean(ref_embs, axis=0)
            precision = LedoitWolf().fit(ref_embs).precision_

            save_path = os.path.join(self.drift_profiles_dir, f"reference_{mode}.npz")
            np.savez(save_path, embs=ref_embs, file_names=ref_files,
                     mean=mean, precision=precision, mode=mode)
            print(f"Reference profile saved: {save_path} ({len(ref_embs)} samples)")

            # Visualise cluster structure coloured by attack type
            metadata_path = METADATA_PATHS["ASVspoof2019LA_train"]
            self._visualize_reference_clusters(ref_embs, ref_files, metadata_path, f"reference_{mode}")

    def _visualize_reference_clusters(self, embeddings, file_names, metadata_path, output_name):
        """
        Generates and saves separate t-SNE and UMAP visualisations coloured by attack ID.
        """

        # 1. Parse metadata [Format: SPEAKER_ID AUDIO_FILE_NAME - SYSTEM_ID KEY]
        try:
            meta_df = pd.read_csv(metadata_path, sep=" ", header=None,
                                  names=["SPEAKER_ID", "AUDIO_FILE_NAME", "-", "SYSTEM_ID", "KEY"])
            id_to_attack = dict(zip(meta_df["AUDIO_FILE_NAME"], meta_df["SYSTEM_ID"]))
        except Exception as e:
            print(f"Error parsing metadata file: {e}")
            return

        # 2. Match samples to attack IDs
        matched_tags = [id_to_attack.get(name.split(".")[0], "Unknown") for name in file_names]
        unique_attacks = sorted(list(set(matched_tags)))
        
        # 3. Dimensionality Reduction
        print("Calculating projections...")
        tsne_2d = TSNE(n_components=2, perplexity=30, random_state=42, init='pca').fit_transform(embeddings)
        umap_reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
        umap_2d = umap_reducer.fit_transform(embeddings)

        # 4. Define a helper for plotting to avoid code duplication
        def save_plot(data, title, filename_suffix):
            plt.figure(figsize=(10, 8))
            for attack in unique_attacks:
                idx = [i for i, tag in enumerate(matched_tags) if tag == attack]
                plt.scatter(data[idx, 0], data[idx, 1], label=attack, alpha=0.6, s=15)
            
            plt.title(f"{title}\n({output_name})")
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', title="Attack Method")
            plt.xlabel("Dimension 1")
            plt.ylabel("Dimension 2")
            plt.tight_layout()
            
            img_path = os.path.join(self.drift_profiles_dir, f"{output_name}_{filename_suffix}.png")
            plt.savefig(img_path, dpi=300)
            plt.close()
            print(f"Saved: {img_path}")

        # 5. Save the two separate images
        save_plot(tsne_2d, "t-SNE Projection (Local Structure)", "tsne")
        save_plot(umap_2d, "UMAP Projection (Global Structure)", "umap")

    def _plot_loss_accuracy(self, losses, accuracies, subtitle: str = ""):
        """
        Plot the loss and accuracy and save the graph to a file
        """
        plt.figure(figsize=(12, 6))
        plt.plot(losses, label="Loss")
        plt.plot(accuracies, label="Accuracy")
        plt.legend()
        plt.title(f"{type(self.model).__name__} Loss and Accuracy" + f" - {subtitle}" if subtitle else "")
        plt.xlabel("Epoch")
        plt.ylabel("Loss/Accuracy")
        plt.savefig(f"./{type(self.model).__name__}_loss_acc_{subtitle}.png")

    def _plot_eer(self, eers, subtitle: str = ""):
        """
        Plot the EER and save the graph to a file
        """
        plt.figure(figsize=(12, 6))
        plt.plot(eers, label="EER")
        plt.legend()
        plt.title(f"{type(self.model).__name__} EER" + f" - {subtitle}" if subtitle else "")
        plt.xlabel("Epoch")
        plt.ylabel("EER")
        plt.savefig(f"./{type(self.model).__name__}_EER_{subtitle}.png")

    def finetune(self, train_dataloader, val_dataloader, numepochs=5, finetune_ssl=False):
        """
        Fine-tune the model on the given dataloader for the given number of epochs.
        TODO: Maybe do finetuning based on steps instead of epochs?

        param train_dataloader: Dataloader loading the training data
        param val_dataloader: Dataloader loading the validation/dev data
        param numepochs: Number of epochs to fine-tune for
        param finetune_ssl: Whether to fine-tune the SSL extractor
        """

        self.model.extractor.finetune = finetune_ssl
        # Use the optimizer but with a smaller learning rate
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-6)
        self.model.train()  # Set model to training mode
        self.statistics = {  # Reset statistics
            "train_losses": [],
            "train_accuracies": [],
            "val_losses": [],
            "val_accuracies": [],
            "val_eers": [],
        }

        for epoch in range(1, numepochs + 1):
            print(f"Starting epoch {epoch} with {len(train_dataloader)} batches")

            accuracies, losses = self.train_epoch(train_dataloader)

            # Save epoch statistics
            epoch_accuracy = np.mean(accuracies)
            epoch_loss = np.mean(losses)
            print(
                f"Finetuning epoch {epoch} finished,",
                f"Finetuning training loss: {np.mean(losses)},",
                f"Finetuning training accuracy: {np.mean(accuracies)}",
            )

            self.statistics["train_losses"].append(epoch_loss)
            self.statistics["train_accuracies"].append(epoch_accuracy)

            self.save_model(f"./{type(self.model).__name__}_finetune_{epoch}.pt")

            epochs_to_val = 1  # Validate every epoch
            if epoch % epochs_to_val == 0:
                val_loss, val_accuracy, eer, *_ = self.val(val_dataloader)
                print(f"Validation loss: {val_loss}, validation accuracy: {val_accuracy*100}%")
                print(f"Validation EER: " + "None" if eer == None else f"{eer*100}%")
                self.statistics["val_losses"].append(val_loss)
                self.statistics["val_accuracies"].append(val_accuracy)
                self.statistics["val_eers"].append(eer)

        self._plot_eer(self.statistics["val_eers"], "Finetuning EER")
        self._plot_loss_accuracy(
            self.statistics["val_losses"], self.statistics["val_accuracies"], "Finetuning Loss & Accuracy"
        )

import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from scipy.stats import wasserstein_distance
from sklearn.covariance import LedoitWolf
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score


class DriftMonitor:
    def __init__(self, reference_path: str, session_dir: str | None = None):
        """
        Loads a reference profile (.npz) and prepares a session folder for outputs.

        param reference_path: Path to a reference .npz profile.
        param session_dir:    Directory to save all outputs. If None, a new timestamped
                              directory is created automatically. Pass a shared directory
                              when analysing multiple reference modes in one eval run.
        """
        if not os.path.exists(reference_path):
            raise FileNotFoundError(f"Reference profile not found: {reference_path}")

        data = np.load(reference_path, allow_pickle=True)
        self.ref_embs: np.ndarray = data["embs"]
        self.ref_file_names: np.ndarray = data["file_names"]
        self.mode: str = str(data["mode"])

        # Use pre-computed statistics if available (saved by generate_drift_reference),
        # otherwise compute now. LedoitWolf is a regularised shrinkage estimator —
        # numerically stable for high-dimensional embeddings unlike EmpiricalCovariance.
        if "mean" in data and "precision" in data:
            self.mean: np.ndarray = data["mean"]
            self.precision: np.ndarray = data["precision"]
        else:
            self.mean = np.mean(self.ref_embs, axis=0)
            self.precision = LedoitWolf().fit(self.ref_embs).precision_

        if session_dir is not None:
            self.session_dir = session_dir
        else:
            base_dir = "/storage/brno2/home/xproke14/PP1/detectors/Drift_monitoring/drift_analysis/"
            timestamp = datetime.now().strftime("%d-%m_%H-%M-%S")
            self.session_dir = os.path.join(base_dir, timestamp)

        os.makedirs(self.session_dir, exist_ok=True)
        print(f"DriftMonitor ready (mode={self.mode}). Session: {self.session_dir}")

    # ------------------------------------------------------------------
    # Profile saving
    # ------------------------------------------------------------------

    def save_eval_profile(
        self,
        embs: np.ndarray,
        file_names: np.ndarray,
        logits: np.ndarray | None = None,
        labels: np.ndarray | None = None,
        subtitle: str = "eval",
    ) -> str:
        """
        Saves evaluation embeddings, file names, labels, and (optionally) logits for offline analysis.

        param labels: Integer array of ground-truth labels (0=bonafide, 1=spoof).
                      Saved to enable bonafide-vs-spoof AUROC in offline analysis.
        """
        safe = subtitle.replace("/", "_").replace(".", "_")
        path = os.path.join(self.session_dir, f"eval_profile_{safe}.npz")
        arrays = {"embs": embs, "file_names": file_names}
        if logits is not None:
            arrays["logits"] = logits
        if labels is not None:
            arrays["labels"] = labels
        np.savez(path, **arrays)
        print(f"Eval profile saved: {path}")
        return path

    # ------------------------------------------------------------------
    # Per-sample metrics (return arrays, not scalars)
    # ------------------------------------------------------------------

    def get_mahalanobis_per_sample(self, test_embs: np.ndarray) -> np.ndarray:
        """
        Mahalanobis distance from the reference mean for each test sample.
        Formula: sqrt((x - mu)^T * Precision * (x - mu))
        Returns array of shape (N,).
        """
        delta = test_embs - self.mean
        # The quadratic form is mathematically >= 0, but floating-point error can
        # make it slightly negative for samples very close to the mean (in-domain),
        # which would turn sqrt into NaN. Clip at 0 to stay numerically safe.
        m2 = np.sum(np.dot(delta, self.precision) * delta, axis=1)
        return np.sqrt(np.maximum(m2, 0.0))

    def get_energy_per_sample(self, logits: np.ndarray, T: float = 1.0) -> np.ndarray:
        """
        Negative energy score per sample from raw model logits.
        E(x) = -T * log(sum(exp(logit_i / T)))
        Higher (less negative) = more out-of-distribution.
        Returns array of shape (N,).
        """
        return -T * np.log(np.sum(np.exp(logits / T), axis=1))

    # ------------------------------------------------------------------
    # Aggregate metrics (scalars, for backward compatibility)
    # ------------------------------------------------------------------

    def get_mahalanobis_drift(self, test_embs: np.ndarray) -> float:
        """Mean Mahalanobis distance across all test samples."""
        return float(np.mean(self.get_mahalanobis_per_sample(test_embs)))

    def get_wasserstein_drift(self, test_embs: np.ndarray) -> float:
        """
        Average Wasserstein-1 distance per embedding dimension (marginal approximation).
        Captures global distributional shift between reference and test sets.
        """
        n_dims = test_embs.shape[1]
        return float(np.mean([
            wasserstein_distance(self.ref_embs[:, i], test_embs[:, i])
            for i in range(n_dims)
        ]))

    def get_energy_score(self, logits: np.ndarray, T: float = 1.0) -> float:
        """Mean energy score across all test samples."""
        return float(np.mean(self.get_energy_per_sample(logits, T)))

    # ------------------------------------------------------------------
    # Per-attack analysis
    # ------------------------------------------------------------------

    def analyze_per_attack(
        self,
        eval_embs: np.ndarray,
        eval_logits: np.ndarray,
        file_names: np.ndarray,
        metadata_key: str,
        known_attack_ids: list[str],
    ) -> pd.DataFrame:
        """
        Computes drift metrics per attack type and AUROC for each metric.

        Parameters
        ----------
        eval_embs       : Embeddings for all eval samples, shape (N, D)
        eval_logits     : Raw logits for all eval samples, shape (N, C)
        file_names      : Audio file names matching each embedding row
        metadata_key    : Key into drift_config.METADATA_PATHS / METADATA_COLUMNS
        known_attack_ids: List of attack IDs seen during training (from drift_config)

        Returns per-attack DataFrame and prints AUROC for each metric.
        """
        from drift_config import METADATA_PATHS, METADATA_COLUMNS, ATTACK_TYPE_COLUMN, METADATA_SEP

        # Load metadata and build file_id -> attack_type mapping
        meta_path = METADATA_PATHS[metadata_key]
        columns = METADATA_COLUMNS[metadata_key]
        attack_col = ATTACK_TYPE_COLUMN[metadata_key]
        sep = METADATA_SEP.get(metadata_key, " ")

        meta_df = pd.read_csv(meta_path, sep=sep, header=None, names=columns)
        id_to_attack = dict(zip(meta_df["AUDIO_FILE_NAME"], meta_df[attack_col]))

        # Strip extension from file names for matching
        attack_tags = np.array([
            id_to_attack.get(fn.split(".")[0], "unknown") for fn in file_names
        ])

        # Per-sample scores
        mahal_scores = self.get_mahalanobis_per_sample(eval_embs)
        energy_scores = self.get_energy_per_sample(eval_logits)

        # Build per-attack summary
        rows = []
        unique_attacks = sorted(set(attack_tags))
        for attack in unique_attacks:
            mask = attack_tags == attack
            group_embs = eval_embs[mask]
            is_known = attack in known_attack_ids or attack == "-"  # "-" = bonafide

            rows.append({
                "attack_id":      attack,
                "known":          is_known,
                "n_samples":      int(mask.sum()),
                "wasserstein":    self.get_wasserstein_drift(group_embs),
                "mahal_mean":     float(np.mean(mahal_scores[mask])),
                "mahal_median":   float(np.median(mahal_scores[mask])),
                "energy_mean":    float(np.mean(energy_scores[mask])),
                "energy_median":  float(np.median(energy_scores[mask])),
            })

        results_df = pd.DataFrame(rows).sort_values("wasserstein", ascending=False)

        # AUROC — binary label: 0 = known, 1 = unknown
        # Only makes sense if both classes present
        is_unknown_per_sample = np.array([
            attack_tags[i] not in known_attack_ids and attack_tags[i] != "-"
            for i in range(len(attack_tags))
        ]).astype(int)

        print(f"\n--- [PER-ATTACK DRIFT ANALYSIS: mode={self.mode}] ---")
        print(results_df.to_string(index=False))

        auroc_results: dict[str, float] = {}
        if len(set(is_unknown_per_sample)) == 2:
            auroc_mahal = roc_auc_score(is_unknown_per_sample, mahal_scores)
            auroc_energy = roc_auc_score(is_unknown_per_sample, energy_scores)
            attack_to_wass = dict(zip(results_df["attack_id"], results_df["wasserstein"]))
            wass_per_sample = np.array([attack_to_wass.get(a, 0.0) for a in attack_tags])
            auroc_wass = roc_auc_score(is_unknown_per_sample, wass_per_sample)

            auroc_results = {
                "auroc_mahalanobis": auroc_mahal,
                "auroc_energy":      auroc_energy,
                "auroc_wasserstein": auroc_wass,
            }
            print(f"\nAUROC (Mahalanobis):  {auroc_mahal:.4f}")
            print(f"AUROC (Energy):       {auroc_energy:.4f}")
            print(f"AUROC (Wasserstein):  {auroc_wass:.4f}")
        else:
            print("\n[NOTICE] Only one class present (known or unknown) — skipping AUROC.")

        csv_path = os.path.join(self.session_dir, f"per_attack_{metadata_key}_{self.mode}.csv")
        results_df.to_csv(csv_path, index=False)
        print(f"Per-attack results saved: {csv_path}")

        return results_df, auroc_results

    # ------------------------------------------------------------------
    # Visualisations
    # ------------------------------------------------------------------

    def visualize_drift_tsne(self, test_embs: np.ndarray, subtitle: str = "eval") -> None:
        combined = np.vstack([self.ref_embs, test_embs])
        proj = TSNE(n_components=2, perplexity=30, random_state=42, init="pca").fit_transform(combined)

        ref_proj = proj[:len(self.ref_embs)]
        test_proj = proj[len(self.ref_embs):]

        plt.figure(figsize=(10, 8))
        plt.scatter(ref_proj[:, 0], ref_proj[:, 1], color="gray", label="Reference", alpha=0.7, s=10)
        plt.scatter(test_proj[:, 0], test_proj[:, 1], color="red", label="Evaluation", alpha=0.2, s=15)
        plt.title(f"t-SNE Drift Overlay: {subtitle} (ref={self.mode})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.session_dir, f"drift_tsne_{subtitle}.png"), dpi=300)
        plt.close()

    def visualize_drift_umap(self, test_embs: np.ndarray, subtitle: str = "eval") -> None:
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit(self.ref_embs)
        ref_proj = reducer.embedding_
        test_proj = reducer.transform(test_embs)

        plt.figure(figsize=(10, 8))
        plt.scatter(ref_proj[:, 0], ref_proj[:, 1], color="orange", label="Reference", alpha=0.6, s=10)
        plt.scatter(test_proj[:, 0], test_proj[:, 1], color="blue", label="Evaluation", alpha=0.1, s=5)
        plt.title(f"UMAP Drift Overlay: {subtitle} (ref={self.mode})")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.session_dir, f"drift_umap_{subtitle}.png"), dpi=300)
        plt.close()

    def visualize_drift_contours(self, test_embs: np.ndarray, subtitle: str = "eval", method: str = "umap") -> None:
        """KDE density contour for reference + scatter for evaluation samples."""
        print(f"Calculating {method.upper()} for contour visualisation...")

        if method.lower() == "umap":
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit(self.ref_embs)
            ref_proj = reducer.embedding_
            test_proj = reducer.transform(test_embs)
        else:
            combined = np.vstack([self.ref_embs, test_embs])
            proj = TSNE(n_components=2, perplexity=30, random_state=42, init="pca").fit_transform(combined)
            ref_proj = proj[:len(self.ref_embs)]
            test_proj = proj[len(self.ref_embs):]

        plt.figure(figsize=(10, 8))
        sns.kdeplot(x=ref_proj[:, 0], y=ref_proj[:, 1],
                    fill=True, thresh=0.05, levels=10, cmap="Greys", alpha=0.5, label="Reference Density")
        plt.scatter(test_proj[:, 0], test_proj[:, 1],
                    color="blue", s=10, alpha=0.4, label="Evaluation Samples", edgecolors="none")
        plt.title(f"{method.upper()} Density Contour: {subtitle} (ref={self.mode})")
        plt.legend()
        plt.xlabel(f"{method.upper()} 1")
        plt.ylabel(f"{method.upper()} 2")
        plt.tight_layout()

        path = os.path.join(self.session_dir, f"drift_contour_{method}_{subtitle}.png")
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Contour plot saved: {path}")

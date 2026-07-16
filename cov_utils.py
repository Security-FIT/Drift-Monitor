"""
Shared Mahalanobis distance model with optional covariance regularization and
per-dimension standardization.

Used by per_cluster_classification.py, bootstrap_ci_analysis.py and
cov_regularization_sweep.py so the drift metric is computed identically
everywhere. All of it works from saved reference/eval embeddings — no model
inference is involved.

Why: the reference embedding covariance is near rank-1 (a few outlier
dimensions dominate), so LedoitWolf barely shrinks and the plain Mahalanobis
precision is numerically fragile (condition number ~1e17). Regularization (ridge
/ shrinkage) floors the tiny variances; per-dim standardization removes the
dominant-magnitude outlier dimensions before estimating the covariance.

cov_reg spec format: "none" | "ledoitwolf" | "ridge:<c>" | "shrink:<a>" | "pca:<k>"
  none       reuse the LedoitWolf precision saved in the .npz (exact baseline)
  ledoitwolf recompute LedoitWolf from the embeddings
  ridge:c    Sigma_sample + c * (trace/d) * I   (c = fraction of mean variance)
  shrink:a   ShrunkCovariance(shrinkage=a)
  pca:k      Mahalanobis in the top-k PCA subspace
"""

import numpy as np
from scipy import stats
from sklearn.covariance import LedoitWolf, ShrunkCovariance


def fit_threshold(self_dist: np.ndarray, method: str = "percentile", tail: float = 95.0) -> float:
    """
    Threshold on a reference self-distance distribution at the given tail
    probability (e.g. tail=95 -> 95th percentile / 0.95 quantile).

    method:
      percentile  empirical quantile (current default, distribution-free)
      gaussian    mean + sigma * z(tail)      (symmetric; supervisor's start)
      gamma       Gamma fit, quantile         (right-skewed, loc fixed at 0)
      lognorm     Log-normal fit, quantile    (right-skewed)
      skewnorm    Skew-normal fit, quantile   (allows skew either way)

    The parametric fits model the (typically right-skewed) self-distance tail
    and give a smoother, tunable threshold than the raw percentile. Falls back
    to the empirical percentile if a fit fails.
    """
    q = tail / 100.0
    d = np.asarray(self_dist, dtype=np.float64)
    d = d[np.isfinite(d)]
    if method == "percentile" or len(d) < 50:
        return float(np.percentile(d, tail))
    # Subsample for stable, fast parametric fits on very large references.
    if len(d) > 20000:
        d = np.random.default_rng(0).choice(d, 20000, replace=False)
    try:
        if method == "gaussian":
            return float(stats.norm.ppf(q, loc=d.mean(), scale=d.std()))
        if method == "gamma":
            a, loc, scale = stats.gamma.fit(d, floc=0)
            return float(stats.gamma.ppf(q, a, loc=loc, scale=scale))
        if method == "lognorm":
            s, loc, scale = stats.lognorm.fit(d, floc=0)
            return float(stats.lognorm.ppf(q, s, loc=loc, scale=scale))
        if method == "skewnorm":
            a, loc, scale = stats.skewnorm.fit(d)
            return float(stats.skewnorm.ppf(q, a, loc=loc, scale=scale))
    except Exception:
        return float(np.percentile(d, tail))
    raise ValueError(f"unknown threshold_method: {method}")


def parse_cov_reg(spec) -> tuple[str, float | None]:
    """Parse a cov_reg spec string into (method, param)."""
    if spec in (None, "", "none"):
        return ("none", None)
    if ":" in spec:
        method, param = spec.split(":", 1)
        return (method, float(param))
    return (spec, None)


class RefModel:
    """
    Mahalanobis distance model for one reference cloud, with optional per-dim
    standardization and covariance regularization. Build it from a loaded .npz
    (must contain 'embs'; for cov_reg='none' also 'mean' and 'precision').
    """

    def __init__(self, npz, cov_reg: str = "none", standardize: bool = False):
        method, param = parse_cov_reg(cov_reg)
        self.method = method
        self.is_pca = (method == "pca")

        embs = np.asarray(npz["embs"], dtype=np.float64)

        # Per-dimension standardization (z-score) estimated from the reference.
        # Equalises outlier dimensions with huge magnitude before covariance
        # estimation. Stored so eval embeddings get the same transform.
        if standardize:
            self.center = embs.mean(axis=0)
            self.scale = embs.std(axis=0) + 1e-8
            embs = (embs - self.center) / self.scale
        else:
            self.center = None
            self.scale = None

        self._ref_embs = embs  # in the working (possibly standardized) space

        if method == "none" and not standardize:
            # Exact baseline: reuse the precision saved at reference-generation time.
            self.mean = np.asarray(npz["mean"], dtype=np.float64)
            self.precision = np.asarray(npz["precision"], dtype=np.float64)
        elif self.is_pca:
            self.mean = embs.mean(axis=0)
            cov = np.cov(embs, rowvar=False)
            ev, evec = np.linalg.eigh(cov)
            idx = np.argsort(ev)[::-1][: int(param)]
            self.components = evec[:, idx]            # (d, k)
            self.var = np.clip(ev[idx], 1e-12, None)  # per-PC variance
        else:
            self.mean = embs.mean(axis=0)
            self.precision = np.linalg.inv(self._covariance(embs, method, param))

    @staticmethod
    def _covariance(embs: np.ndarray, method: str, param) -> np.ndarray:
        if method in ("none", "ledoitwolf"):
            return LedoitWolf().fit(embs).covariance_
        if method == "ridge":
            cov = np.cov(embs, rowvar=False)
            d = cov.shape[0]
            c = 0.1 if param is None else param
            lam = c * np.trace(cov) / d
            return cov + lam * np.eye(d)
        if method == "shrink":
            a = 0.5 if param is None else param
            return ShrunkCovariance(shrinkage=a).fit(embs).covariance_
        raise ValueError(f"unknown cov_reg method: {method}")

    def _transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if self.scale is not None:
            x = (x - self.center) / self.scale
        return x

    def _dist_in_space(self, x: np.ndarray) -> np.ndarray:
        """Mahalanobis distance for points already in the working space."""
        if self.is_pca:
            z = (x - self.mean) @ self.components
            m2 = np.sum(z * z / self.var, axis=1)
        else:
            delta = x - self.mean
            m2 = np.sum(np.dot(delta, self.precision) * delta, axis=1)
        return np.sqrt(np.maximum(m2, 0.0))  # clip: m2 >= 0, guard float noise

    def dist(self, x: np.ndarray) -> np.ndarray:
        """Mahalanobis distance of raw embeddings x to this reference."""
        return self._dist_in_space(self._transform(x))

    def self_distances(self) -> np.ndarray:
        """Self-distance of the reference embeddings (for the threshold)."""
        return self._dist_in_space(self._ref_embs)

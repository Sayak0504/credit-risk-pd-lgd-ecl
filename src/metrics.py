"""Credit-risk model validation metrics."""
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import brier_score_loss, roc_auc_score


def gini(y, p):
    """Gini (Accuracy Ratio) = 2*AUC - 1."""
    return 2 * roc_auc_score(y, p) - 1


def ks_stat(y, p):
    """Kolmogorov-Smirnov: max distance between score CDFs of defaulters and non-defaulters."""
    y, p = np.asarray(y), np.asarray(p)
    return ks_2samp(p[y == 1], p[y == 0]).statistic


def calibration_gap(y, p, n_bins=10):
    """Expected Calibration Error over quantile (decile) bins:
    weighted mean |observed default rate - mean predicted PD|."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    gap = 0.0
    for b in range(len(edges) - 1):
        mask = idx == b
        if mask.any():
            gap += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return gap


def psi(expected, actual, n_bins=10):
    """Population Stability Index of a score between two samples (bins from `expected`)."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def pd_report(y, p):
    return {
        "roc_auc": roc_auc_score(y, p),
        "gini": gini(y, p),
        "ks": ks_stat(y, p),
        "brier": brier_score_loss(y, p),
        "calibration_gap": calibration_gap(y, p),
        "mean_pd": float(np.mean(p)),
        "observed_dr": float(np.mean(y)),
    }

"""Binary-classification metrics, threshold selection, calibration and bootstrap CIs.

Rule used throughout the project: thresholds are chosen on VAL, then applied to TEST.
"""
from __future__ import annotations

import numpy as np
from sklearn import metrics as skm


def _safe(fn, *a, **k):
    try:
        return float(fn(*a, **k))
    except ValueError:
        return float("nan")


def ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error for the positive-class probability."""
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def binary_metrics(y, p, threshold: float = 0.5) -> dict:
    """y: {0,1}; p: probability of class 1."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    yhat = (p >= threshold).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "threshold": float(threshold),
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "accuracy": float(skm.accuracy_score(y, yhat)),
        "balanced_accuracy": _safe(skm.balanced_accuracy_score, y, yhat),
        "precision": float(skm.precision_score(y, yhat, zero_division=0)),
        "recall": float(skm.recall_score(y, yhat, zero_division=0)),
        "specificity": float(spec),
        "f1": float(skm.f1_score(y, yhat, zero_division=0)),
        "mcc": _safe(skm.matthews_corrcoef, y, yhat),
        "roc_auc": _safe(skm.roc_auc_score, y, p),
        "pr_auc": _safe(skm.average_precision_score, y, p),
        "log_loss": _safe(skm.log_loss, y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]),
        "brier": float(np.mean((p - y) ** 2)),
        "ece": ece_score(y, p),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def threshold_max_f1(y, p) -> float:
    prec, rec, thr = skm.precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(thr) else 0
    return float(thr[i]) if len(thr) else 0.5


def threshold_at_recall(y, p, target: float) -> float:
    """Highest threshold whose recall on (y, p) is >= target.
    Used for the edge gate: it must almost never block a real photocard."""
    y = np.asarray(y)
    pos = np.sort(np.asarray(p)[y == 1])
    if len(pos) == 0:
        return 0.5
    k = int(np.floor((1 - target) * len(pos)))  # number of positives we may lose
    return float(pos[min(k, len(pos) - 1)])


def threshold_at_precision(y, p, target: float) -> float:
    """Lowest threshold whose precision is >= target (server gate: few false accepts)."""
    prec, _, thr = skm.precision_recall_curve(y, p)
    ok = np.where(prec[:-1] >= target)[0]
    return float(thr[ok[0]]) if len(ok) else float(thr[-1]) if len(thr) else 0.5


def bootstrap_ci(y, p, threshold: float, metric: str = "f1", n: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI of a thresholded or ranking metric."""
    y = np.asarray(y)
    p = np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        vals.append(binary_metrics(y[i], p[i], threshold)[metric])
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def per_group_accuracy(y, p, groups, threshold: float) -> dict:
    """Accuracy per group (e.g. origin: photocard_full / inner_photo / external:x)."""
    y = np.asarray(y)
    yhat = (np.asarray(p) >= threshold).astype(int)
    groups = np.asarray(groups)
    out = {}
    for g in np.unique(groups):
        m = groups == g
        out[str(g)] = {"n": int(m.sum()), "accuracy": float((yhat[m] == y[m]).mean())}
    return out


def mcnemar(y, pred_a, pred_b) -> dict:
    """McNemar test (exact binomial) between two classifiers' predictions on the same set."""
    from scipy.stats import binomtest

    y = np.asarray(y)
    a_ok = np.asarray(pred_a) == y
    b_ok = np.asarray(pred_b) == y
    b01 = int((a_ok & ~b_ok).sum())
    b10 = int((~a_ok & b_ok).sum())
    n = b01 + b10
    pval = 1.0 if n == 0 else float(binomtest(b01, n, 0.5).pvalue)
    return {"a_right_b_wrong": b01, "a_wrong_b_right": b10, "p_value": pval}


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (family-wise error control for several tests vs one reference)."""
    p = np.asarray(pvals, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    if not len(q):
        return out
    order = np.argsort(q)
    adj = np.minimum(1.0, np.maximum.accumulate((len(q) - np.arange(len(q))) * q[order]))
    res = np.empty_like(q)
    res[order] = adj
    out[ok] = res
    return out

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import norm
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


def macro_specificity(cm: np.ndarray) -> float:
    total = cm.sum()
    values = []
    for c in range(cm.shape[0]):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        tn = total - tp - fp - fn
        values.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    return float(np.mean(values))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str]) -> Dict[str, Any]:
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    p = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    r = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "macro_specificity": macro_specificity(cm),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        "per_class": {name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                             "support": int(cm[i].sum())} for i, name in enumerate(class_names)},
        "confusion_matrix": cm.tolist(),
    }


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = norm.ppf(1 - (1 - confidence) / 2)
    phat = successes / n
    denom = 1 + z ** 2 / n
    centre = (phat + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, iterations: int = 5000,
                 confidence: float = 0.95, seed: int = 2026) -> Dict[str, Dict[str, float]]:
    rng = np.random.RandomState(seed)
    n = len(y_true)
    accs = np.empty(iterations)
    f1s = np.empty(iterations)
    for i in range(iterations):
        idx = rng.choice(n, size=n, replace=True)
        accs[i] = accuracy_score(y_true[idx], y_pred[idx])
        f1s[i] = f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)
    lo, hi = 100 * (1 - confidence) / 2, 100 * (1 - (1 - confidence) / 2)
    return {
        "accuracy": {"lower": float(np.percentile(accs, lo)), "upper": float(np.percentile(accs, hi))},
        "macro_f1": {"lower": float(np.percentile(f1s, lo)), "upper": float(np.percentile(f1s, hi))},
    }


def probability_scores(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    probs = probs / probs.sum(axis=1, keepdims=True)
    n, c = probs.shape
    onehot = np.eye(c)[y_true]
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(n), y_true], 1e-12, 1.0))))
    brier = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf < hi) if b < n_bins - 1 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return {"nll": nll, "brier": brier, "ece": float(ece)}

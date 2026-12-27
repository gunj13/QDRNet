# utils.py
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, matthews_corrcoef, cohen_kappa_score,
                             confusion_matrix)


def compute_metrics(y_true, y_pred, num_classes=5) -> dict:
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return {
        "acc":       round(accuracy_score(y_true, y_pred) * 100, 2),
        "f1":        round(f1_score(y_true, y_pred, average="weighted",
                                    zero_division=0) * 100, 2),
        "precision": round(precision_score(y_true, y_pred, average="weighted",
                                            zero_division=0) * 100, 2),
        "recall":    round(recall_score(y_true, y_pred, average="weighted",
                                         zero_division=0) * 100, 2),
        "mcc":       round(matthews_corrcoef(y_true, y_pred), 4),
        "qwk":       round(cohen_kappa_score(y_true, y_pred, weights="quadratic"), 4),
        "kappa":     round(cohen_kappa_score(y_true, y_pred), 4),
    }


def per_class_acc(y_true, y_pred, num_classes=5) -> dict:
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return {
        f"DR{c}": round((y_pred[y_true == c] == c).mean() * 100, 2)
        for c in range(num_classes) if (y_true == c).sum() > 0
    }


def print_metrics(metrics: dict, per_class: dict = None):
    print("\n" + "─" * 48)
    for k, v in metrics.items():
        print(f"  {k.upper():10s} {v}")
    if per_class:
        print("\n  Per-class accuracy:")
        for k, v in per_class.items():
            print(f"    {k}: {v:.2f}%")
    print("─" * 48)


# ── Full metric set used by the experiments ───────────────────────────────
K = 5
NAMES = [f"DR{k}" for k in range(K)]


def macro_auc_curve(y, prob):
    """Macro AUC exactly as in the paper's evaluate.py: AUC of the vertically averaged OvR ROC curve."""
    yb = np.eye(K)[y]
    curves = [roc_curve(yb[:, i], prob[:, i])[:2] for i in range(K) if 0 < yb[:, i].sum() < len(y)]
    all_fpr = np.unique(np.concatenate([c[0] for c in curves]))
    mean_tpr = np.mean([np.interp(all_fpr, f, t) for f, t in curves], axis=0)
    return auc(all_fpr, mean_tpr)


def binary_op(y, pred, prob, thr_grade):
    """Referable (>= DR2) or vision-threatening (>= DR3) operating point from the 5-class output."""
    yt, yp = (y >= thr_grade).astype(int), (pred >= thr_grade).astype(int)
    score = prob[:, thr_grade:].sum(1)
    tp = ((yt == 1) & (yp == 1)).sum(); fn = ((yt == 1) & (yp == 0)).sum()
    tn = ((yt == 0) & (yp == 0)).sum(); fp = ((yt == 0) & (yp == 1)).sum()
    out = {"sens": 100 * tp / max(tp + fn, 1), "spec": 100 * tn / max(tn + fp, 1)}
    out["auc"] = 100 * roc_auc_score(yt, score) if 0 < yt.sum() < len(yt) else float("nan")
    return out


def compute_all(y, pred, prob):
    y, pred, prob = np.asarray(y), np.asarray(pred), np.asarray(prob)
    m = {
        "acc": 100 * accuracy_score(y, pred),
        "qwk": cohen_kappa_score(y, pred, weights="quadratic"),
        "lwk": cohen_kappa_score(y, pred, weights="linear"),
        "kappa_unweighted": cohen_kappa_score(y, pred),
        "mcc": matthews_corrcoef(y, pred),
        "f1_weighted": 100 * f1_score(y, pred, average="weighted", zero_division=0),
        "f1_macro": 100 * f1_score(y, pred, average="macro", zero_division=0),
        "prec_weighted": 100 * precision_score(y, pred, average="weighted", zero_division=0),
        "prec_macro": 100 * precision_score(y, pred, average="macro", zero_division=0),
        "rec_macro": 100 * recall_score(y, pred, average="macro", zero_division=0),  # = balanced accuracy
        "auc_macro_curve": 100 * macro_auc_curve(y, prob),
        "auc_macro_mean": 100 * roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=list(range(K))),
    }
    cm = confusion_matrix(y, pred, labels=list(range(K)))
    m["confusion"] = cm.tolist()
    m["confusion_rownorm"] = (cm / np.maximum(cm.sum(1, keepdims=True), 1)).round(4).tolist()
    for k in range(K):
        tp = cm[k, k]; fn = cm[k].sum() - tp; fp = cm[:, k].sum() - tp; tn = cm.sum() - tp - fn - fp
        sens = 100 * tp / max(tp + fn, 1); prec = 100 * tp / max(tp + fp, 1)
        m[f"{NAMES[k]}_n"] = int(cm[k].sum())
        m[f"{NAMES[k]}_sens"] = sens
        m[f"{NAMES[k]}_spec"] = 100 * tn / max(tn + fp, 1)
        m[f"{NAMES[k]}_prec"] = prec
        m[f"{NAMES[k]}_f1"] = 2 * prec * sens / max(prec + sens, 1e-9)
        m[f"{NAMES[k]}_auc"] = 100 * roc_auc_score((y == k).astype(int), prob[:, k]) if 0 < (y == k).sum() < len(y) else float("nan")
    for tag, g in (("referable", 2), ("vtdr", 3)):
        for kk, v in binary_op(y, pred, prob, g).items():
            m[f"{tag}_{kk}"] = v
    return m


_FAST = {
    "acc": lambda y, p, pr: 100 * accuracy_score(y, p),
    "qwk": lambda y, p, pr: cohen_kappa_score(y, p, weights="quadratic"),
    "kappa_unweighted": lambda y, p, pr: cohen_kappa_score(y, p),
    "mcc": lambda y, p, pr: matthews_corrcoef(y, p),
    "f1_macro": lambda y, p, pr: 100 * f1_score(y, p, average="macro", zero_division=0),
    "f1_weighted": lambda y, p, pr: 100 * f1_score(y, p, average="weighted", zero_division=0),
    "auc_macro_mean": lambda y, p, pr: 100 * roc_auc_score(y, pr, multi_class="ovr", average="macro", labels=list(range(K))),
    "auc_macro_curve": lambda y, p, pr: 100 * macro_auc_curve(y, pr),
}


def metric(name, y, pred, prob):
    """Single metric, fast path for bootstrap loops (falls back to compute_all)."""
    f = _FAST.get(name)
    return f(y, pred, prob) if f else compute_all(y, pred, prob)[name]

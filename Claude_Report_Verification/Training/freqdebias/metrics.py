import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, classification_report

def compute_metrics(labels, scores, threshold=0.5):
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores).astype(float)
    auc = roc_auc_score(labels, scores) if len(np.unique(labels)) == 2 else float("nan")
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    pred = (scores >= threshold).astype(int)
    return {
        "auc": float(auc),
        "eer": eer,
        "confusion_matrix": confusion_matrix(labels, pred).tolist(),
        "classification_report": classification_report(labels, pred, zero_division=0),
    }

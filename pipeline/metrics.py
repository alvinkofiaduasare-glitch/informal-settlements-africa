# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Accuracy metrics for 3-class maps with focus on the informal class (2)."""

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    cohen_kappa_score,
    matthews_corrcoef,
    f1_score,
)


def pontius(cm):
    p = cm / cm.sum()
    q = abs(p.sum(0) - p.sum(1)).sum() / 2
    d = 1 - np.trace(p)
    return q, d - q


def scores(y, pred, prob=None):
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    tp = cm[2, 2]
    fp = cm[:, 2].sum() - tp
    fn = cm[2, :].sum() - tp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    qd, ad = pontius(cm)
    yb = y == 2
    pb = pred == 2
    out = dict(
        OA=np.trace(cm) / cm.sum(),
        kappa=cohen_kappa_score(y, pred),
        macroF1=f1_score(y, pred, average="macro"),
        F1_inf=f1,
        IoU_inf=iou,
        P_inf=prec,
        R_inf=rec,
        MCC_inf=matthews_corrcoef(yb, pb),
        quantity_dis=qd,
        allocation_dis=ad,
        cm=cm.tolist(),
    )
    if prob is not None:
        from sklearn.metrics import average_precision_score, roc_auc_score

        out["AP_inf"] = average_precision_score(yb, prob)
        out["AUC_inf"] = roc_auc_score(yb, prob)
    return out


def evaluate(y, P, fold, thr=None):
    pred = P.argmax(1)
    per = [
        scores(y[fold == k], pred[fold == k], P[fold == k, 2]) for k in np.unique(fold)
    ]
    pooled = scores(y, pred, P[:, 2])
    keys = [
        "OA",
        "kappa",
        "macroF1",
        "F1_inf",
        "IoU_inf",
        "P_inf",
        "R_inf",
        "MCC_inf",
        "AP_inf",
        "AUC_inf",
    ]
    sd = {k + "_sd": float(np.std([p[k] for p in per])) for k in keys}
    return {
        "pooled": pooled,
        "fold_sd": sd,
        "per_fold": [{k: p[k] for k in keys} for p in per],
    }

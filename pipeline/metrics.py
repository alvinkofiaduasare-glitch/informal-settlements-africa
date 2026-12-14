# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Accuracy metrics for 3-class maps with focus on the informal class (2).

Stage: 6 (models, helper). Imported by the model and evaluation scripts.
    scores(y, pred, prob)    overall accuracy, kappa, macro F1, and for class 2: F1, IoU, precision (user's
                             accuracy), recall (producer's accuracy), MCC, AP and AUC; Pontius quantity and
                             allocation disagreement.
    evaluate(y, P, fold)     the same scores on all out-of-fold predictions plus the spread across folds.
"""

import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    cohen_kappa_score,
    matthews_corrcoef,
    f1_score,
)


def pontius(cm):
    """Pontius and Millones (2011) disagreement from a confusion matrix:
    quantity = wrong class totals, allocation = right totals in the wrong places."""
    p = cm / cm.sum()
    q = abs(p.sum(0) - p.sum(1)).sum() / 2  # quantity disagreement
    d = 1 - np.trace(p)  # total disagreement
    return q, d - q  # (quantity, allocation)


def scores(y, pred, prob=None):
    """All metrics for one set of reference labels `y` and map labels `pred`. `prob` = P(informal), optional."""
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])  # rows = reference, columns = map
    tp = cm[2, 2]  # informal correctly mapped
    fp = cm[:, 2].sum() - tp  # mapped informal but not informal
    fn = cm[2, :].sum() - tp  # informal but mapped as something else
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    qd, ad = pontius(cm)
    yb = y == 2  # informal yes/no for the binary scores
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

        out["AP_inf"] = average_precision_score(yb, prob)  # area under the precision-recall curve
        out["AUC_inf"] = roc_auc_score(yb, prob)
    return out


def evaluate(y, P, fold, thr=None):
    """Scores of out-of-fold class probabilities P (cells x 3): pooled over all folds, plus per fold
    and the standard deviation across folds. The map class is the most probable class."""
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

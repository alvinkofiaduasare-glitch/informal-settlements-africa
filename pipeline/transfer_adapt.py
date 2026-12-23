# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Leave-one-city-out (LOCO) and few-shot adaptation for informal settlements using the interpreter labels.
Features: Sentinel-2 + Sentinel-1 cell features + Accra zero-shot XGB/U-Net probabilities (stacking).
Training labels: consensus cells (both interpreters agree). Test: consensus cells of the held-out city, design-based
(Stehman) estimator with weights N_h/n_h, identical to score_transfer.py, so arms are comparable to zero-shot.
Arms:  ZS        Accra maps as they are
       LOCO      trained on the other labelled cities only
       LOCAL     5-fold spatial-block CV (3.2 km blocks, same as Accra) on the city's own labels only
       LOCO+LOC  other cities + the city's own training folds
       LC_n      LOCO+LOC with n local cells (learning curve); 3 repeats with different block layouts.
A cell keeps all its epochs in one fold. Threshold: chosen on inner OOF predictions of the training set
(maximising design-weighted F1, each city's weights normalised to sum 1).

Stage: 16 (transfer test: can local labels or other cities fix the transfer?).
Inputs:  {WORK_ROOT}/transfer/feat_<city>.parquet (extract_labelled.py), returned label sheets,
         {MULTI_DIR}/transfer_scores_zero_shot.csv (score_transfer.py, for the ZS arm).
Outputs: {MULTI_DIR}/transfer_scores_adaptation.csv: F1, UA, PA and areas per target, city, arm and repeat.
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import numpy as np, pandas as pd, xgboost as xgb, json, sys

UP = f"{LABELS_DIR}/multicity"  # returned label sheets
PF = f"{MULTI_DIR}"
CITIES = os.environ.get("ISA_CITIES", "kumasi,lagos,nairobi,dar,capetown,juba,kano,tamale,monrovia").split(",")
EP = [2017, 2020, 2023, 2026]
# Build one table of all labelled cells of the labelled cities (all nine by default; ISA_CITIES picks a subset), with the consensus informal settlement target.
D = []
for c in CITIES:
    F = pd.read_parquet(f"{WORK_ROOT}/transfer/feat_{c}.parquet")
    L = {
        i: pd.read_csv(
            f"{UP}/{c}/validation/validation_labels_{i}.csv", dtype=str
        ).set_index("cell_id")
        for i in ["KO", "YB"]
    }
    for e in EP:
        f = F[F.epoch == e].copy()
        ids = f.cell_id.values
        lab = {i: L[i].loc[ids, f"label_{e}"].values for i in L}
        du = {i: L[i].loc[ids, informal_col(L[i], e)].values for i in L}
        ok = np.isin(lab["KO"], ["1", "2", "3"]) & np.isin(lab["YB"], ["1", "2", "3"])  # both interpreters gave a usable code (1-3)
        dK = (du["KO"] == "Y") | (lab["KO"] == "3")  # Informal settlement yes for KO (code 3, the narrow informal class, always counts as informal settlements)
        dY = (du["YB"] == "Y") | (lab["YB"] == "3")
        f["y_informal"] = np.where(ok & (dK == dY), dK.astype(float), np.nan)  # target = informal settlements where both agree, missing where they disagree
        D.append(f)
D = pd.concat(D, ignore_index=True)
D["block"] = D.city + "_" + (D.row // 32).astype(str) + "_" + (D.col // 32).astype(str)  # 3.2 km spatial block, named by city so blocks never span two cities
FE = [c for c in D.columns if c[:3] in ("S2_", "S1_", "P_x", "P_u")]  # features: S2, S1 and the Accra zero-shot XGB / U-Net probabilities (stacking)


def wts(d):
    # Design weights N_h / n_h, normalised so each city and epoch sums to 1 (cities count equally).
    n = d.groupby(["city", "epoch", "stratum_id"]).cell_id.transform("count")
    w = d.N_h / n
    return w / d.assign(w=w).groupby(["city", "epoch"]).w.transform("sum")


def wf1(y, p, w):
    # Weighted F1, UA and PA of yes/no predictions p against y.
    tp = (w * (p & y)).sum()
    ua = tp / max((w * p).sum(), 1e-12)
    pa = tp / max((w * y).sum(), 1e-12)
    return 2 * ua * pa / max(ua + pa, 1e-12), ua, pa


def fit(tr, ycol, seed=0):
    # The stacking learner: a shallow XGBoost (300 trees, depth 3).
    m = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.7,
        min_child_weight=2,
        tree_method="hist",
        n_jobs=int(os.environ.get('ISA_NJOBS', 4)),
        random_state=seed,
        verbosity=0,
    )
    m.fit(tr[FE], tr[ycol])
    return m


def fit_thr(tr, ycol, seed=0):
    """model on all training rows + threshold from inner 3-fold (by block) OOF probabilities"""
    ub = tr.block.unique()
    rng = np.random.default_rng(seed)
    fb = dict(zip(ub, rng.permutation(len(ub)) % 3))
    fo = tr.block.map(fb).values
    oof = np.zeros(len(tr))
    for k in range(3):
        m = fit(tr[fo != k], ycol, seed)
        oof[fo == k] = m.predict_proba(tr.loc[fo == k, FE])[:, 1]
    y = tr[ycol].values.astype(bool)
    w = wts(tr).values
    ts = np.linspace(0.05, 0.9, 35)
    t = ts[np.argmax([wf1(y, oof >= t, w)[0] for t in ts])]
    return fit(tr, ycol, seed), t


def score(te, ycol, pred):
    # Design-based scores on a test city, as in score_transfer.py; areas are averaged over the 4 epochs.
    n = te.groupby(["epoch", "stratum_id"]).cell_id.transform("count")
    w = (te.N_h / n).values
    y = te[ycol].values.astype(bool)
    f1, ua, pa = wf1(y, pred, w)
    return dict(
        F1=f1,
        UA=ua,
        PA=pa,
        ref_km2=(w * y).sum() / 100 / len(EP),
        map_km2=(w * pred).sum() / 100 / len(EP),
    )


def cell_folds(te, seed):
    # 5 spatial-block folds of a city's cells (all epochs of a cell share a fold).
    ub = te.block.unique()
    rng = np.random.default_rng(seed)
    fb = dict(zip(ub, rng.permutation(len(ub)) % 5))
    return te.block.map(fb).values


rows = []
ZS = pd.read_csv(f"{PF}/transfer_scores_zero_shot.csv")  # zero-shot scores, copied in as the ZS arm
for ycol, zmap in [("y_informal", "informal_ensemble")]:
    for c in os.environ.get("ISA_TARGETS", ",".join(CITIES)).split(","):
        d = D[D[ycol].notna()]
        te = d[d.city == c].copy()
        other = d[d.city != c]
        z = ZS[(ZS.city == c) & (ZS.reference == "consensus") & (ZS["map"] == zmap)]
        rows.append(
            dict(
                target=ycol[2:],
                city=c,
                arm="ZS",
                rep=0,
                F1=z.F1.mean(),
                UA=z.UA.mean(),
                PA=z.PA.mean(),
            )
        )
        m, t = fit_thr(other, ycol)  # LOCO: train on the other five cities only
        p = m.predict_proba(te[FE])[:, 1] >= t
        rows.append(
            dict(
                target=ycol[2:], city=c, arm="LOCO", rep=0, thr=t, **score(te, ycol, p)
            )
        )
        # Local arms: 5-fold spatial CV inside the test city, repeated with 3 block layouts.
        for rep in range(3):
            fo = cell_folds(te, 100 + rep)
            for arm in ["LOCAL", "LOCO+LOC"] + [f"LC_{n}" for n in (25, 50, 100, 200)]:
                pred = np.zeros(len(te), bool)
                skip = False
                for k in range(5):
                    trl = te[fo != k]
                    if arm.startswith("LC_"):
                        n = int(arm[3:])
                        cells = trl.cell_id.unique()
                        if n >= len(cells):
                            skip = True
                            break
                        keep = np.random.default_rng(rep * 10 + k).choice(  # learning curve: keep n random local training cells
                            cells, n, replace=False
                        )
                        trl = trl[trl.cell_id.isin(keep)]
                    tr = trl if arm == "LOCAL" else pd.concat([other, trl])  # LOCAL uses own cells only; the others add the other cities
                    if tr[ycol].sum() < 5:  # too few positive cells to train: predict 'no'
                        pred[fo == k] = False
                        continue
                    m, t = fit_thr(tr, ycol, rep)
                    pred[fo == k] = m.predict_proba(te.loc[fo == k, FE])[:, 1] >= t
                if not skip:
                    rows.append(
                        dict(
                            target=ycol[2:],
                            city=c,
                            arm=arm,
                            rep=rep,
                            **score(te, ycol, pred),
                        )
                    )
        print(ycol, c, "done", flush=True)
R = pd.DataFrame(rows)
R.to_csv(f"{PF}/transfer_scores_adaptation{os.environ.get('ISA_PART', '')}.csv", index=False, float_format="%.4f")
S = R.groupby(["target", "city", "arm"]).F1.agg(["mean", "std"]).round(2)
print(S.unstack("arm")["mean"].to_string())
print(S.unstack("arm")["std"].to_string())

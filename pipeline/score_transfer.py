# Copyright (c) 2026 Alvin Kofi Adu-Asare
# SPDX-License-Identifier: MIT
"""Zero-shot transfer scoring: design-based (Stehman 2014) accuracy of the Accra models in each city against the
blind interpreter labels. Strata come from the 2023 zero-shot map, so for every epoch and map the stratified
estimator with weights N_h/n_h is used (map classes need not equal strata). SEs: stratified bootstrap (1,000).
Reference per epoch: core = label 3; DUF = duf Y (label 3 implies Y); built = label 2 or 3; label 9 excluded.
Reference sets: each interpreter alone, and consensus (cells where both agree on that variable).

Stage: 16 (transfer test: scoring of the zero-shot maps).
Inputs:  per city: the key (analyst_only), the two returned label sheets in {LABELS_DIR}/multicity/<city>/validation/,
         and the zero-shot maps in {WORK_ROOT}/<city>/.
Outputs: {MULTI_DIR}/transfer_scores_zero_shot.csv (UA, PA, F1, OA, areas per city, epoch, reference and map)
         and {MULTI_DIR}/interpreter_agreement.csv.
Run:     python pipeline/score_transfer.py [cities]   (default: the six labelled cities)
"""

from config import *  # noqa: F403  (paths: DATA_ROOT, WORK_ROOT, OUT_DIR, MULTI_DIR, LABELS_DIR, EXT_DIR, CODE_DIR)
import sys, json, numpy as np, pandas as pd, rasterio
from sklearn.metrics import cohen_kappa_score

UP = f"{LABELS_DIR}/multicity"  # returned label sheets
PF = f"{MULTI_DIR}"
WK = f"{WORK_ROOT}"
CITIES = sys.argv[1:] or ["kumasi", "lagos", "nairobi", "dar", "capetown", "juba"]
EP = [2017, 2020, 2023, 2026]
UT = {2017: "2017", 2020: "2020", 2023: "2023", 2026: "2026h"}
rng = np.random.default_rng(2026)
B = 1000  # bootstrap repetitions for the standard errors


def maps(c, e, r, k):
    # Yes/no map layers at the sample cells: DUF from the ensemble, XGBoost alone and U-Net alone,
    # core informal (alone and only inside DUF) and built-up.
    with rasterio.open(f"{WK}/{c}/deprived_fabric_{e}.tif") as d:
        ens = d.read(4)[r, k]
    with rasterio.open(f"{WK}/{c}/core_informal_{e}.tif") as d:
        core = d.read(2)[r, k]
    with rasterio.open(f"{WK}/{c}/pred_xgb_{e}.tif") as d:
        xgb = d.read(6)[r, k]
    U = np.load(f"{WK}/{c}/pred_unetgpu_{UT[e]}.npy", mmap_mode="r")
    un = np.asarray(U[:, r, k]).argmax(0)
    return dict(
        duf_ensemble=ens == 2,
        duf_xgb=xgb == 2,
        duf_unet=un == 2,
        core=core == 2,
        core_nested=(core == 2) & (ens == 2),
        built_ensemble=(ens == 1) | (ens == 2),
    )


def est(m, ref, w, h):
    """weighted UA, PA, F1, OA for binary map m vs ref; ref area (cells) ; bootstrap SE of F1 and area"""

    def f(idx):
        # Scores on a set of sample rows idx, weighting each cell by N_h / n_h.
        mm, rr, ww = m[idx], ref[idx], w[idx]
        tp = (ww * (mm & rr)).sum()
        ua = tp / max((ww * mm).sum(), 1e-9)
        pa = tp / max((ww * rr).sum(), 1e-9)
        f1 = 2 * ua * pa / max(ua + pa, 1e-9)
        oa = (ww * (mm == rr)).sum() / ww.sum()
        return ua, pa, f1, oa, (ww * rr).sum(), (ww * mm).sum()

    base = f(np.arange(len(m)))
    # Stratified bootstrap: resample cells with replacement inside each stratum.
    groups = [np.where(h == g)[0] for g in np.unique(h)]
    bs = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        bs.append(f(idx))
    bs = np.array(bs)
    return dict(
        UA=base[0],
        PA=base[1],
        F1=base[2],
        OA=base[3],
        F1_se=bs[:, 2].std(),
        ref_km2=base[4] / 100,
        ref_km2_se=bs[:, 4].std() / 100,
        map_km2=base[5] / 100,
    )


rows = []
agree = []
for c in CITIES:
    K = pd.read_csv(f"{PF}/{c}/validation/analyst_only/validation_key.csv")
    L = {
        i: pd.read_csv(f"{UP}/{c}/validation/validation_labels_{i}.csv", dtype=str)
        .set_index("cell_id")
        .loc[K.cell_id]
        for i in ["KO", "YB"]
    }
    r, k = K.grid_row.values, K.grid_col.values
    h = K.stratum_id.values  # stratum of each sample cell
    Nh = K.groupby("stratum_id").N_h.first()  # stratum sizes (cells in the map)
    for e in EP:
        M = maps(c, e, r, k)
        lab = {i: L[i][f"label_{e}"].astype(str).values for i in L}
        duf = {i: L[i][f"duf_{e}"].astype(str).values for i in L}
        valid = {i: np.isin(lab[i], ["1", "2", "3"]) for i in L}  # codes 1-3 are usable; 9 or blank are not
        refs = {}
        for i in L:
            refs[i] = dict(
                core=lab[i] == "3",
                duf=(duf[i] == "Y") | (lab[i] == "3"),  # core informal always counts as DUF
                built=np.isin(lab[i], ["2", "3"]),
                ok=valid[i],
            )
        both = valid["KO"] & valid["YB"]  # cells both interpreters could label
        a3 = both & (lab["KO"] == lab["YB"])
        ad = both & (refs["KO"]["duf"] == refs["YB"]["duf"])
        agree.append(
            dict(
                city=c,
                epoch=e,
                n_both=int(both.sum()),
                kappa_label=cohen_kappa_score(lab["KO"][both], lab["YB"][both]),
                kappa_duf=cohen_kappa_score(
                    refs["KO"]["duf"][both], refs["YB"]["duf"][both]
                ),
                agree_label=a3.sum() / both.sum(),
                agree_duf=ad.sum() / both.sum(),
                core_KO=int(refs["KO"]["core"][both].sum()),
                core_YB=int(refs["YB"]["core"][both].sum()),
            )
        )
        # Three reference sets; consensus keeps only cells where both agree on that variable.
        sets = {
            "KO": {v: (refs["KO"][v], valid["KO"]) for v in ["core", "duf", "built"]},
            "YB": {v: (refs["YB"][v], valid["YB"]) for v in ["core", "duf", "built"]},
            "consensus": {
                "core": (
                    refs["KO"]["core"],
                    both & (refs["KO"]["core"] == refs["YB"]["core"]),
                ),
                "duf": (refs["KO"]["duf"], ad),
                "built": (
                    refs["KO"]["built"],
                    both & (refs["KO"]["built"] == refs["YB"]["built"]),
                ),
            },
        }
        for sname, S in sets.items():
            for mname, mv in M.items():
                var = mname.split("_")[0]
                ref, ok = S[var]
                nh = pd.Series(h[ok]).value_counts()  # usable sample cells per stratum
                w = np.array([Nh[g] / nh[g] for g in h[ok]])  # design weight of each usable cell
                res = est(mv[ok], ref[ok], w, h[ok])
                rows.append(
                    dict(
                        city=c,
                        epoch=e,
                        reference=sname,
                        map=mname,
                        n=int(ok.sum()),
                        **res,
                    )
                )
    print(c, "done", flush=True)
R = pd.DataFrame(rows)
A = pd.DataFrame(agree)
R.to_csv(f"{PF}/transfer_scores_zero_shot.csv", index=False, float_format="%.4f")
A.to_csv(f"{PF}/interpreter_agreement.csv", index=False, float_format="%.3f")
pd.set_option("display.width", 250)
print(A.round(2).to_string())
print(
    R[(R.reference == "consensus")]
    .pivot_table(index=["city", "map"], columns="epoch", values="F1")
    .round(2)
    .to_string()
)

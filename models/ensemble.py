"""
Ansamblis.
1) Svoriai (>=0, suma 1) ir bendras log-daugiklis parenkami minimizuojant OOF MAPE.
2) Segmentų daugikliai: kiekvienam objektų segmentui (butai, namai, sklypai, komercinės / kita)
   atskiras log-poslinkis, parinktas pagal OOF ir sutrauktas link bendro (glodinimas).
Daugiklis koreguoja log-modelio poslinkį: MAPE optimumas yra žemiau medianos.
Viskas parenkama pagal OOF; atidėtas test rinkinys įvertinamas vieną kartą.

    python models/ensemble.py lgb_seeds cat_full xgb_full knn_reg
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, REPORTS
from train import metrics, PREDS

SEGMENTS = {
    "butai": ["apartment", "penthouse", "duplex", "studio"],
    "namai": ["villa", "townhouse", "finca"],
    "sklypai": ["plot"],
    "kita": ["commercial", "other", "parking"],
}
SHRINK = 200        # glodinimo stiprumas (objektų skaičius)


def mape(y, p):
    return 100 * np.mean(np.abs(np.exp(p) - np.exp(y)) / np.exp(y))


def segment_of(types: pd.Series) -> np.ndarray:
    m = {t: s for s, ts in SEGMENTS.items() for t in ts}
    return types.map(m).fillna("kita").values


def main(exps):
    df = pd.read_parquet(PROC / "base.parquet")
    tr, te = ~df["is_test"].values, df["is_test"].values
    y = df["y"].values
    seg = segment_of(df["type"])
    O = np.column_stack([np.load(PREDS / f"{e}.npz")["oof"][tr] for e in exps])
    T = np.column_stack([np.load(PREDS / f"{e}__test.npy") for e in exps])
    n = len(exps)

    # 1) svoriai + bendras poslinkis
    def loss(v):
        w = np.abs(v[:n]) / np.abs(v[:n]).sum()
        return mape(y[tr], O @ w + v[n])

    best = None
    for start in [np.r_[np.ones(n) / n, 0.0]] + [np.r_[np.eye(n)[i] * 0.7 + 0.3 / n, 0.0] for i in range(n)]:
        r = minimize(loss, start, method="Nelder-Mead", options=dict(maxiter=6000, xatol=1e-4, fatol=1e-5))
        if best is None or r.fun < best.fun:
            best = r
    w = np.abs(best.x[:n]) / np.abs(best.x[:n]).sum()
    c = best.x[n]
    oof_b, test_b = O @ w, T @ w

    # 2) segmentų poslinkiai (sutraukti link bendro c)
    seg_tr, seg_te = seg[tr], seg[te]
    shifts = {}
    for s in SEGMENTS:
        m = seg_tr == s
        if m.sum() == 0:
            shifts[s] = c
            continue
        opt = minimize_scalar(lambda d: mape(y[tr][m], oof_b[m] + d), bounds=(-0.6, 0.3), method="bounded").x
        shifts[s] = float((m.sum() * opt + SHRINK * c) / (m.sum() + SHRINK))
    sh_tr = np.array([shifts[s] for s in seg_tr])
    sh_te = np.array([shifts[s] for s in seg_te])

    rows = []
    for i, e in enumerate(exps):
        rows.append({"modelis": e, "svoris": round(w[i], 3), "OOF_MAPE": round(mape(y[tr], O[:, i]), 2),
                     "TEST_MAPE": round(mape(y[te], T[:, i]), 2)})
    res = {
        "be_poslinkio": metrics(y[te], test_b),
        "bendras_poslinkis": metrics(y[te], test_b + c),
        "segmentu_poslinkiai": metrics(y[te], test_b + sh_te),
    }
    oof = {"bendras_poslinkis": metrics(y[tr], oof_b + c), "segmentu_poslinkiai": metrics(y[tr], oof_b + sh_tr)}
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nbendras log-poslinkis {c:+.3f} (×{np.exp(c):.3f})")
    print("segmentų daugikliai:", {s: f"×{np.exp(v):.3f}" for s, v in shifts.items()})
    for k, v in oof.items():
        print(f"OOF  {k:20s} MAPE {v['MAPE']:.2f}  MdAPE {v['MdAPE']:.2f}  R2log {v['R2_log']:.3f}")
    for k, v in res.items():
        print(f"TEST {k:20s} MAPE {v['MAPE']:.2f}  MdAPE {v['MdAPE']:.2f}  R2log {v['R2_log']:.3f}")

    use_seg = oof["segmentu_poslinkiai"]["MAPE"] < oof["bendras_poslinkis"]["MAPE"]
    final_te = test_b + (sh_te if use_seg else c)
    seg_rep = {s: {"n": int((seg_te == s).sum()), "MAPE": round(mape(y[te][seg_te == s], final_te[seg_te == s]), 2)}
               for s in SEGMENTS if (seg_te == s).any()}
    print("TEST pagal segmentą:", seg_rep)
    json.dump({"exps": exps, "weights": dict(zip(exps, w.round(4).tolist())), "log_shift": c,
               "segment_shifts": shifts if use_seg else None,
               "oof": oof, "test": res, "test_by_segment": seg_rep,
               "chosen": "segmentu_poslinkiai" if use_seg else "bendras_poslinkis"},
              open(REPORTS / "ensemble.json", "w"), indent=2, default=float)
    np.save(PREDS / "ensemble__test.npy", final_te)


if __name__ == "__main__":
    main(sys.argv[1:] or ["lgb_seeds", "cat_full", "xgb_full", "knn_reg"])

"""
Ansamblis: svoriai (>=0, suma 1) ir bendras daugiklis c parenkami minimizuojant OOF MAPE.
Daugiklis c koreguoja log-modelio poslinkį: MAPE optimumas yra žemiau medianos.
Galutinis įvertinimas — atidėtas test rinkinys (vieną kartą).
    python src/ensemble.py lgb_full cat_full xgb_full knn_reg
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, REPORTS
from train import metrics, PREDS


def mape(y, p):
    return 100 * np.mean(np.abs(np.exp(p) - np.exp(y)) / np.exp(y))


def main(exps):
    df = pd.read_parquet(PROC / "base.parquet")
    tr = ~df["is_test"].values
    te = df["is_test"].values
    y = df["y"].values
    O = np.column_stack([np.load(PREDS / f"{e}.npz")["oof"][tr] for e in exps])
    T = np.column_stack([np.load(PREDS / f"{e}__test.npy") for e in exps])
    n = len(exps)

    def loss(v):
        w = np.abs(v[:n]) / np.abs(v[:n]).sum()
        return mape(y[tr], O @ w + v[n])

    best = minimize(loss, np.r_[np.ones(n) / n, 0.0], method="Nelder-Mead",
                    options=dict(maxiter=4000, xatol=1e-4, fatol=1e-5))
    w = np.abs(best.x[:n]) / np.abs(best.x[:n]).sum()
    c = best.x[n]
    rows = []
    for i, e in enumerate(exps):
        rows.append({"exp": e, "weight": round(w[i], 3),
                     "OOF_MAPE": round(mape(y[tr], O[:, i]), 2), "TEST_MAPE": round(mape(y[te], T[:, i]), 2),
                     "TEST_MAPE_scaled": round(mape(y[te], T[:, i] + c), 2)})
    oof_m = metrics(y[tr], O @ w + c)
    test_m = metrics(y[te], T @ w + c)
    test_eq = metrics(y[te], T.mean(1))
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nlog-daugiklis c = {c:+.3f} (×{np.exp(c):.3f})")
    print("ANSAMBLIS OOF :", {k: round(v, 3) for k, v in oof_m.items()})
    print("ANSAMBLIS TEST:", {k: round(v, 3) for k, v in test_m.items()})
    print("Vidurkis TEST :", {k: round(v, 3) for k, v in test_eq.items()})
    json.dump({"exps": exps, "weights": w.tolist(), "log_shift": c, "oof": oof_m, "test": test_m},
              open(REPORTS / "ensemble.json", "w"), indent=2)
    np.save(PREDS / "ensemble__test.npy", T @ w + c)


if __name__ == "__main__":
    main(sys.argv[1:] or ["lgb_full", "cat_full", "xgb_full", "knn_reg"])

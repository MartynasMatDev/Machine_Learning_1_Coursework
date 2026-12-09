"""
Rezultatų analizė: grafikai → analysis/figures/res_*.png, ataskaita → analysis/RESULTS.md.

    python analysis/results_analysis.py

Reikia: reports/results.csv, reports/ensemble.json, data/processed/preds/ (po run_all.py),
models/trained/lgb_seeds.joblib (požymių svarbai), experiments/*/ensemble.json (versijų istorijai).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "models"))
from style import plt, save, titled, BLUE, ORANGE, AQUA, GRAY, LIGHT_GRAY, TEXT2   # noqa: E402
from config import PROC, REPORTS, TRAINED                                         # noqa: E402

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
PREDS = PROC / "preds"
dec = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")

ABLATION = [("lgb_basic", "tik bazė"), ("lgb_feat", "+ features žymos"), ("lgb_loc", "+ vietos kodavimas"),
            ("lgb_text", "+ aprašymų regex"), ("lgb_tfidf", "+ TF-IDF"), ("lgb_geo", "+ geografija"),
            ("lgb_knn", "+ KNN comps"), ("lgb_colors", "+ spalvos"), ("lgb_clip", "+ CLIP balai, kambariai"),
            ("lgb_full", "+ CLIP embedding'ai"), ("lgb_sel", "be KNN ir spalvų")]
NAMES = {"knn_reg": "KNN (savas)", "rf_tab": "Random Forest", "xgb_full": "XGBoost", "cat_q": "CatBoost kvant.",
         "lgb_sel_q": "LightGBM kvant. (sel)", "cat_sel": "CatBoost", "cat_full": "CatBoost (visi)",
         "lgb_q": "LightGBM kvant.", "lgb_full": "LightGBM (visi)", "lgb_sel": "LightGBM (sel)",
         "lgb_seeds": "LightGBM 3 seed'ai", "nn_multi": "NN multi", "nn_huber": "NN Huber", "nn_img": "NN img",
         "nn_mlp": "NN MLP", "ensemble": "ANSAMBLIS (main)"}
SEGMENTS = {"butai": ["apartment", "penthouse", "duplex", "studio"], "namai": ["villa", "townhouse", "finca"],
            "sklypai": ["plot"], "komercinės / kita": ["commercial", "other", "parking"]}


def mape(y, p):
    return 100 * np.mean(np.abs(np.exp(p) - np.exp(y)) / np.exp(y))


def hbar(ax, labels, values, colors, fmt=lambda v: dec(v), pad=0.2):
    ax.barh(labels, values, color=colors, height=0.68)
    for i, v in enumerate(values):
        ax.text(v + pad, i, fmt(v), va="center", fontsize=8, color=TEXT2)
    ax.grid(axis="y", visible=False)


def main():
    df = pd.read_parquet(PROC / "base.parquet")
    te, tr = df["is_test"].values, ~df["is_test"].values
    y = df["y"].values
    res = pd.read_csv(REPORTS / "results.csv").set_index("exp")
    ens = json.loads((REPORTS / "ensemble.json").read_text())
    f = {}

    # 1. ablacija
    ab = [(lab, res.loc[e, "MAPE"]) for e, lab in ABLATION if e in res.index]
    labs, vals = zip(*ab)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    cols = [LIGHT_GRAY if i and vals[i] > vals[i - 1] else BLUE for i in range(len(vals))]
    hbar(ax, labs[::-1], vals[::-1], cols[::-1])
    ax.set_xlim(20, max(vals) + 2)
    ax.set_xlabel("CV MAPE, % (mažiau — geriau)")
    titled(ax, "Ablacija: kiekvienos požymių grupės indėlis",
           "LightGBM, 5-fold CV; pilka — žingsnis rezultato nepagerino")
    save(fig, FIG / "res_01_ablacija.png")
    f["ablation"] = ab

    # 2. modelių palyginimas test rinkinyje
    rows = []
    for e in NAMES:
        p = PREDS / f"{e}__test.npy"
        if p.exists():
            rows.append((NAMES[e], mape(y[te], np.load(p)), e))
    rows.sort(key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(8, 5.6))
    col = [BLUE if e == "ensemble" else (AQUA if e.startswith("nn_") else GRAY) for _, _, e in rows]
    hbar(ax, [r[0] for r in rows], [r[1] for r in rows], col)
    ax.set_xlim(15, max(r[1] for r in rows) + 4)
    ax.set_xlabel("Test MAPE, % (n = 1 799; mažiau — geriau)")
    titled(ax, "Modelių palyginimas atidėtame test rinkinyje",
           "Žalsva — neuroniniai tinklai, pilka — kiti modeliai, mėlyna — galutinis ansamblis")
    save(fig, FIG / "res_02_modeliu_palyginimas.png")
    f["test_rows"] = rows

    # 3. ansamblio svoriai
    w = pd.Series(ens["weights"]).sort_values()
    w = w[w > 0.001]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    hbar(ax, [NAMES.get(k, k) for k in w.index], w.values * 100,
         [AQUA if k.startswith("nn_") else GRAY for k in w.index], fmt=lambda v: f"{v:.0f} %", pad=0.5)
    ax.set_xlabel("Svoris ansamblyje, %")
    titled(ax, "Ansamblio svoriai", "Parinkti minimizuojant OOF MAPE; žalsva — neuroniniai tinklai")
    save(fig, FIG / "res_03_ansamblio_svoriai.png")

    # 4. MAPE pagal segmentą: geriausias medžių modelis vs ansamblis
    seg_map = {t: s for s, ts in SEGMENTS.items() for t in ts}
    seg = df["type"].map(seg_map).fillna("komercinės / kita").values[te]
    pe, pl = np.load(PREDS / "ensemble__test.npy"), np.load(PREDS / "lgb_seeds__test.npy")
    segs = list(SEGMENTS)
    a = [mape(y[te][seg == s], pl[seg == s]) for s in segs]
    b = [mape(y[te][seg == s], pe[seg == s]) for s in segs]
    n = [(seg == s).sum() for s in segs]
    x = np.arange(len(segs))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, a, 0.38, color=GRAY, label="LightGBM 3 seed'ai")
    ax.bar(x + 0.2, b, 0.38, color=BLUE, label="Ansamblis (main)")
    for i in range(len(segs)):
        ax.text(x[i] - 0.2, a[i] + 0.8, dec(a[i], 1), ha="center", fontsize=8, color=TEXT2)
        ax.text(x[i] + 0.2, b[i] + 0.8, dec(b[i], 1), ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(x, [f"{s}\n(n={k})" for s, k in zip(segs, n)])
    ax.set_ylabel("Test MAPE, %")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    titled(ax, "Paklaida pagal objektų segmentą", "Sklypų ir komercinių patalpų kaina prognozuojama sunkiausiai")
    save(fig, FIG / "res_04_mape_pagal_segmenta.png")
    f["seg"] = list(zip(segs, n, a, b))

    # 5. prognozė vs tikra kaina
    yt, pt = np.exp(y[te]), np.exp(pe)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(yt, pt, s=9, color=BLUE, alpha=0.45, linewidths=0)
    lo, hi = min(yt.min(), pt.min()) * 0.8, max(yt.max(), pt.max()) * 1.2
    ax.plot([lo, hi], [lo, hi], color=TEXT2, lw=1, ls="--")
    ax.fill_between([lo, hi], [lo * 0.8, hi * 0.8], [lo * 1.2, hi * 1.2], color=LIGHT_GRAY, alpha=0.35, lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Tikra kaina, €")
    ax.set_ylabel("Prognozė, €")
    within = np.mean(np.abs(pt / yt - 1) <= 0.2) * 100
    titled(ax, "Prognozė ir tikra kaina (test)", f"Pilka juosta — ±20 %; joje {within:.0f} % objektų")
    save(fig, FIG / "res_05_prognoze_vs_tikra.png")
    f["within20"] = within
    f["within10"] = np.mean(np.abs(pt / yt - 1) <= 0.1) * 100

    # 6. paklaida pagal kainos dešimtadalį
    q = pd.qcut(yt, 10, labels=False)
    m = [np.mean(np.abs(pt[q == i] / yt[q == i] - 1)) * 100 for i in range(10)]
    edges = np.quantile(yt, np.linspace(0, 1, 11))
    fmt_k = lambda v: f"{v / 1e6:.1f}M".replace(".", ",") if v >= 1e6 else f"{v / 1e3:.0f}k"
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(range(10), m, color=BLUE, width=0.7)
    for i, v in enumerate(m):
        ax.text(i, v + 0.6, dec(v, 1), ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(range(10), [f"{fmt_k(edges[i])}–\n{fmt_k(edges[i + 1])}" for i in range(10)], fontsize=8)
    ax.set_xlabel("Tikros kainos dešimtadalis, €")
    ax.set_ylabel("Test MAPE, %")
    ax.grid(axis="x", visible=False)
    titled(ax, "Paklaida pagal kainos lygį", "Didžiausia — pigiausių (dažnai sklypai, parkingai) ir brangiausių objektų")
    save(fig, FIG / "res_06_klaida_pagal_kaina.png")
    f["dec_first"], f["dec_mid"] = m[0], float(np.median(m[3:8]))

    # 7. požymių svarba (LightGBM, gain)
    mpath = TRAINED / "lgb_seeds.joblib"
    if mpath.exists():
        import joblib
        b_ = joblib.load(mpath)
        imp = np.mean([mm.booster_.feature_importance("gain") for mm in b_["models"]], 0)
        s = pd.Series(imp / imp.sum() * 100, index=b_["columns"]).sort_values().tail(25)
        groups = lambda c: (AQUA if c.startswith(("clip_", "room_", "emb_")) else
                            ORANGE if c.startswith(("txt_", "svd_", "tfidf", "desc")) else BLUE)
        fig, ax = plt.subplots(figsize=(8, 7))
        hbar(ax, s.index, s.values, [groups(c) for c in s.index], fmt=lambda v: dec(v, 1), pad=0.15)
        ax.set_xlabel("Svarba (gain), % visos")
        titled(ax, "25 svarbiausi požymiai (LightGBM)",
               "Mėlyna — lentelė / vieta / geografija, oranžinė — tekstas, žalsva — nuotraukos")
        save(fig, FIG / "res_07_pozymiu_svarba.png")
        f["imp_top"] = s.tail(5)[::-1]

    # 8. versijų istorija
    hist = [("Kita grupė\n(RF + 5 vaizdo pož.)", 30.0)]
    for d, lab in [("v1_bazinis", "v1 bazinis"), ("v2_tekstas_geo_optuna", "v2 tekstas, geo,\nOptuna")]:
        p = ROOT / "experiments" / d / "ensemble.json"
        if p.exists():
            t = json.loads(p.read_text())["test"]
            hist.append((lab, t["MAPE"] if "MAPE" in t else t[json.loads(p.read_text()).get("chosen", "segmentu_poslinkiai")]["MAPE"]))
    hist.append(("v3 main\n(+ neuroniniai tinklai)", ens["test"][ens["chosen"]]["MAPE"]))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(range(len(hist)), [h[1] for h in hist], color=[LIGHT_GRAY] + [GRAY] * (len(hist) - 2) + [BLUE], width=0.6)
    for i, (_, v) in enumerate(hist):
        ax.text(i, v + 0.4, ("~" if i == 0 else "") + dec(v), ha="center", fontsize=9, color=TEXT2)
    ax.set_xticks(range(len(hist)), [h[0] for h in hist], fontsize=9)
    ax.set_ylabel("Test MAPE, %")
    ax.set_ylim(0, max(h[1] for h in hist) * 1.15)
    ax.grid(axis="x", visible=False)
    titled(ax, "Projekto versijų istorija", "Kitos grupės rezultatas — jų pristatyme nurodytas apytikslis MAPE")
    save(fig, FIG / "res_08_versiju_istorija.png")
    f["hist"] = hist

    write_report(res, ens, f)


def write_report(res, ens, f):
    t = ens["test"][ens["chosen"]]
    o = ens["oof"][ens["chosen"]]
    best = [r for r in f["test_rows"] if r[2] != "ensemble"][-1]
    w = {k: v for k, v in sorted(ens["weights"].items(), key=lambda kv: -kv[1]) if v > 0.005}
    nn_share = sum(v for k, v in ens["weights"].items() if k.startswith("nn_")) * 100
    md = f"""# Rezultatų analizė

Sugeneruota `python analysis/results_analysis.py`. Pagrindinis (main) modelis — **medžių modelių ir
neuroninių tinklų ansamblis** su segmentų daugikliais (`models/ensemble.py`, `reports/ensemble.json`).

## Santrauka

| Rodiklis | Reikšmė |
|---|---|
| Test MAPE (n = 1 799) | **{dec(t['MAPE'])} %** |
| Test MdAPE | {dec(t['MdAPE'])} % |
| Test R² (log) | {dec(t['R2_log'], 3)} |
| OOF MAPE (n = 10 223) | {dec(o['MAPE'])} % |
| Prognozių su paklaida ≤ 10 % | {f['within10']:.0f} % |
| Prognozių su paklaida ≤ 20 % | {f['within20']:.0f} % |
| Geriausias atskiras modelis | {best[0]} — {dec(best[1])} % |
| Neuroninių tinklų dalis ansamblyje | {nn_share:.0f} % |

Ansamblio svoriai: {', '.join(f'`{k}` {dec(v)}' for k, v in w.items())}.

**Pagal segmentą (test MAPE):** {'; '.join(f'{s} {dec(b, 1)} % (n={n})' for s, n, a, b in f['seg'])}.
Pagal kainos lygį: pigiausių objektų (1-asis dešimtadalis) MAPE {dec(f['dec_first'], 1)} %, vidutinės kainos — ~{dec(f['dec_mid'], 1)} %
(žr. 6 pav.).

## Grafikai

**1. Ablacija** — kiek kiekviena požymių grupė pagerina LightGBM (5-fold CV).

![](figures/res_01_ablacija.png)

**2. Modelių palyginimas** test rinkinyje.

![](figures/res_02_modeliu_palyginimas.png)

**3. Ansamblio svoriai.**

![](figures/res_03_ansamblio_svoriai.png)

**4. Paklaida pagal segmentą** — ansamblis vs geriausias medžių modelis.

![](figures/res_04_mape_pagal_segmenta.png)

**5. Prognozė ir tikra kaina** (test).

![](figures/res_05_prognoze_vs_tikra.png)

**6. Paklaida pagal kainos lygį.**

![](figures/res_06_klaida_pagal_kaina.png)

**7. Svarbiausi požymiai** (LightGBM, gain).

![](figures/res_07_pozymiu_svarba.png)

**8. Versijų istorija** — žr. `experiments/`.

![](figures/res_08_versiju_istorija.png)
"""
    (HERE / "RESULTS.md").write_text(md, encoding="utf-8")
    print("  → RESULTS.md")


if __name__ == "__main__":
    main()

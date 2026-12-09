"""
Pagrindinio modelio (neuroninio tinklo) rezultatų analizė → analysis/figures/res_*.png, analysis/RESULTS.md.

    python analysis/results_analysis.py

Reikia: models/main/ (python models/nn.py --final), reports/results.csv, data/processed/preds/.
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
from config import PROC, REPORTS, MAIN                                            # noqa: E402

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
PREDS = PROC / "preds"
dec = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")
SEGMENTS = {"butai": ["apartment", "penthouse", "duplex", "studio"], "namai": ["villa", "townhouse", "finca"],
            "sklypai": ["plot"], "komercinės / kita": ["commercial", "other", "parking"]}


def mape(y, p):
    return 100 * np.mean(np.abs(np.exp(p) - np.exp(y)) / np.exp(y))


def hbar(ax, labels, values, colors, fmt=lambda v: dec(v), pad=0.2):
    ax.barh(labels, values, color=colors, height=0.68)
    for i, v in enumerate(values):
        ax.text(v + pad, i, fmt(v), va="center", fontsize=8, color=TEXT2)
    ax.grid(axis="y", visible=False)


def group_of(c):
    if c.startswith(("clip_", "room_")) or c == "n_images":
        return "nuotraukų objektai / kambariai"
    if c.startswith("col_"):
        return "spalvų paletė"
    if c.startswith(("txt_", "svd_")) or c == "desc_len":
        return "aprašymas"
    if c.startswith(("te_", "cnt_", "ppm2_", "loc_", "est_")) or c in ("location", "loc1", "municipality"):
        return "vieta"
    if c.startswith("geo_") or c.startswith("dist_") or c == "is_subarea":
        return "vieta"
    if c.startswith("f_") or c == "n_features":
        return "features žymos"
    return "plotai, kambariai, tipas"


GROUP_COL = {"nuotraukų objektai / kambariai": AQUA, "spalvų paletė": AQUA, "aprašymas": ORANGE,
             "vieta": BLUE, "features žymos": BLUE, "plotai, kambariai, tipas": BLUE}


def permutation(df, te_idx, y_te):
    """Permutacinė svarba test rinkinyje: kiek pablogėja MAPE sumaišius požymį (ar visą grupę)."""
    from features import build_va
    from nn import load_saved, predict_saved, image_arrays
    bundle, nets = load_saved(MAIN / "nn_main.pt")
    tr_idx = df.index[~df["is_test"]]
    tr_idx = tr_idx[df.loc[tr_idx, "noise"].values == 0]
    X, _ = build_va(df, tr_idx, te_idx, set(bundle["opts"]))
    E, M, pos = image_arrays(df)
    p = pos[np.asarray(te_idx)]
    Ei = np.zeros((len(p), E.shape[1], 512), np.float32)
    Mi = np.zeros((len(p), E.shape[1]), bool)
    Ei[p >= 0], Mi[p >= 0] = E[p[p >= 0]].astype(np.float32), M[p[p >= 0]]
    base = mape(y_te, predict_saved(bundle, nets, X, (Ei, Mi)))
    rng = np.random.default_rng(0)
    single = {}
    for c in X.columns:
        Xp = X.copy()
        Xp[c] = X[c].values[rng.permutation(len(X))]
        single[c] = mape(y_te, predict_saved(bundle, nets, Xp, (Ei, Mi))) - base
    groups = {}
    perm = rng.permutation(len(X))
    for g in dict.fromkeys(map(group_of, X.columns)):
        cols = [c for c in X.columns if group_of(c) == g]
        Xp = X.copy()
        Xp[cols] = X[cols].values[perm]
        groups[g] = mape(y_te, predict_saved(bundle, nets, Xp, (Ei, Mi))) - base
    groups["nuotraukų embedding'ai (dėmesio šaka)"] = mape(y_te, predict_saved(bundle, nets, X, (Ei[perm], Mi[perm]))) - base
    return base, pd.Series(single), pd.Series(groups)


def main():
    from features import load_all
    df = load_all()
    te_idx = df.index[df["is_test"]]
    te = df["is_test"].values
    y = df["y"].values
    res = pd.read_csv(REPORTS / "results.csv")
    man = json.loads((MAIN / "manifest.json").read_text())
    pm = np.load(PREDS / "nn_main__test.npy")
    pb = np.load(PREDS / "nn_be_nuotrauku__test.npy") if (PREDS / "nn_be_nuotrauku__test.npy").exists() else None
    f = {"res": res, "man": man}

    # 1. versijų istorija + palyginimas be nuotraukų
    hist = [("Kita grupė\n(RF + 5 vaizdo pož.)", 30.0, LIGHT_GRAY)]
    for d, lab in [("v1_bazinis", "v1 medžių\nansamblis"), ("v2_tekstas_geo_optuna", "v2 medžių\nansamblis"),
                   ("v3_ansamblis", "v3 medžiai +\nNN ansamblis")]:
        p = ROOT / "experiments" / d / "ensemble.json"
        if p.exists():
            e = json.loads(p.read_text())
            t = e["test"]
            hist.append((lab, t["MAPE"] if "MAPE" in t else t[e.get("chosen", "segmentu_poslinkiai")]["MAPE"], GRAY))
    if pb is not None:
        hist.append(("NN be\nnuotraukų", mape(y[te], pb), LIGHT_GRAY))
    hist.append(("NN (main)", mape(y[te], pm), BLUE))
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    ax.bar(range(len(hist)), [h[1] for h in hist], color=[h[2] for h in hist], width=0.6)
    for i, (_, v, _) in enumerate(hist):
        ax.text(i, v + 0.4, ("~" if i == 0 else "") + dec(v), ha="center", fontsize=9, color=TEXT2)
    ax.set_xticks(range(len(hist)), [h[0] for h in hist], fontsize=8.5)
    ax.set_ylabel("Test MAPE, %")
    ax.set_ylim(0, max(h[1] for h in hist) * 1.15)
    ax.grid(axis="x", visible=False)
    titled(ax, "Neuroninis tinklas ir ankstesnės versijos (test, n = 1 799)",
           "Pilka — ankstesnės versijos (experiments/), mėlyna — dabartinis pagrindinis modelis")
    save(fig, FIG / "res_01_palyginimas.png")
    f["hist"] = hist

    # 2. MAPE pagal segmentą
    seg_map = {t: s for s, ts in SEGMENTS.items() for t in ts}
    seg = df["type"].map(seg_map).fillna("komercinės / kita").values[te]
    segs = list(SEGMENTS)
    n = [(seg == s).sum() for s in segs]
    b = [mape(y[te][seg == s], pm[seg == s]) for s in segs]
    x = np.arange(len(segs))
    fig, ax = plt.subplots(figsize=(8, 4))
    if pb is not None:
        a = [mape(y[te][seg == s], pb[seg == s]) for s in segs]
        ax.bar(x - 0.2, a, 0.38, color=LIGHT_GRAY, label="be nuotraukų")
        for i in range(len(segs)):
            ax.text(x[i] - 0.2, a[i] + 0.8, dec(a[i], 1), ha="center", fontsize=8, color=TEXT2)
    else:
        a = [np.nan] * len(segs)
    ax.bar(x + 0.2, b, 0.38, color=BLUE, label="su nuotraukomis (main)")
    for i in range(len(segs)):
        ax.text(x[i] + 0.2, b[i] + 0.8, dec(b[i], 1), ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(x, [f"{s}\n(n={k})" for s, k in zip(segs, n)])
    ax.set_ylabel("Test MAPE, %")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    titled(ax, "Paklaida pagal objektų segmentą", "Neuroninis tinklas su ir be nuotraukų požymių")
    save(fig, FIG / "res_02_mape_pagal_segmenta.png")
    f["seg"] = list(zip(segs, n, a, b))

    # 3. prognozė vs tikra kaina
    yt, pt = np.exp(y[te]), np.exp(pm)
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
    save(fig, FIG / "res_03_prognoze_vs_tikra.png")
    f["within20"], f["within10"] = within, np.mean(np.abs(pt / yt - 1) <= 0.1) * 100

    # 4. paklaida pagal kainos dešimtadalį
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
    titled(ax, "Paklaida pagal kainos lygį", "Didžiausia — pigiausių (dažnai sklypai, parkingai) objektų")
    save(fig, FIG / "res_04_klaida_pagal_kaina.png")
    f["dec_first"], f["dec_mid"] = m[0], float(np.median(m[3:8]))

    # 5–6. permutacinė svarba: grupės ir atskiri požymiai
    base, single, groups = permutation(df, te_idx, y[te])
    g = groups.sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    hbar(ax, g.index, g.values, [AQUA if ("nuotr" in k or "spalv" in k) else
                                 ORANGE if k == "aprašymas" else BLUE for k in g.index],
         fmt=lambda v: "+" + dec(v), pad=0.1)
    ax.set_xlabel("Test MAPE padidėjimas sumaišius grupę, p. p.")
    titled(ax, "Požymių grupių svarba neuroniniam tinklui",
           "Permutacinė svarba; žalsva — iš nuotraukų išgauti požymiai")
    save(fig, FIG / "res_05_grupiu_svarba.png")
    s = single.sort_values().tail(25)
    fig, ax = plt.subplots(figsize=(8, 7))
    hbar(ax, s.index, s.values, [GROUP_COL[group_of(c)] for c in s.index], fmt=lambda v: "+" + dec(v), pad=0.03)
    ax.set_xlabel("Test MAPE padidėjimas sumaišius požymį, p. p.")
    titled(ax, "25 svarbiausi požymiai", "Mėlyna — lentelė / vieta, oranžinė — tekstas, žalsva — nuotraukos")
    save(fig, FIG / "res_06_pozymiu_svarba.png")
    img = single[[c for c in single.index if group_of(c) in ("nuotraukų objektai / kambariai", "spalvų paletė")]]
    img = img.sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    hbar(ax, img.index, img.values, [AQUA] * len(img), fmt=lambda v: "+" + dec(v, 3), pad=0.005)
    ax.set_xlabel("Test MAPE padidėjimas sumaišius požymį, p. p.")
    titled(ax, "Kurie nuotraukų objektai ir spalvos labiausiai lemia kainą",
           "CLIP zero-shot objektai / kambariai / kokybė ir K-means spalvų paletė")
    save(fig, FIG / "res_07_nuotrauku_pozymiai.png")
    f.update(base=base, groups=g[::-1], top=s.tail(8)[::-1], img=img.tail(8)[::-1])
    write_report(f)


def write_report(f):
    res, man = f["res"], f["man"]
    r = res.set_index(["exp", "eval"])
    row = lambda e, ev: r.loc[(e, ev)] if (e, ev) in r.index else None
    L = ["# Rezultatų analizė — neuroninis tinklas (main)", "",
         "Sugeneruota `analysis/results_analysis.py`. Visi skaičiai — atidėtame test rinkinyje (1 799 objektai, "
         "modelis jų nematė), jei nenurodyta kitaip. Ankstesnių versijų (medžių ansamblių) analizė — "
         "[`experiments/`](../experiments/).", "",
         "## Pagrindiniai skaičiai", "", "| Modelis | CV MAPE | Test MAPE | Test MdAPE | Test R² (log) |",
         "|---|---|---|---|---|"]
    for e, lab in [("nn_main", "**NN su nuotraukomis (main)**"), ("nn_be_nuotrauku", "NN be nuotraukų")]:
        cv, t = row(e, "CV"), row(e, "test")
        if t is None:
            continue
        L.append(f"| {lab} | {dec(cv['MAPE']) + ' %' if cv is not None else '—'} | {dec(t['MAPE'])} % | "
                 f"{dec(t['MdAPE'])} % | {dec(t['R2_log'], 3)} |")
    L += ["", f"Prognozės, patenkančios į ±10 % nuo tikros kainos: **{f['within10']:.0f} %**, į ±20 %: "
          f"**{f['within20']:.0f} %**.", "",
          "## 1. Palyginimas su ankstesnėmis versijomis", "", "![](figures/res_01_palyginimas.png)", "",
          "| Versija | Test MAPE |", "|---|---|"]
    L += [f"| {h[0].replace(chr(10), ' ')} | {('~' if 'Kita' in h[0] else '') + dec(h[1])} % |" for h in f["hist"]]
    L += ["", "## 2. Paklaida pagal segmentą", "", "![](figures/res_02_mape_pagal_segmenta.png)", "",
          "| Segmentas | n | Be nuotraukų | Su nuotraukomis |", "|---|---|---|---|"]
    L += [f"| {s} | {n} | {dec(a, 1)} % | {dec(b, 1)} % |" for s, n, a, b in f["seg"]]
    L += ["", "## 3. Prognozė ir tikra kaina", "", "![](figures/res_03_prognoze_vs_tikra.png)", "",
          "## 4. Paklaida pagal kainos lygį", "", "![](figures/res_04_klaida_pagal_kaina.png)", "",
          f"Pigiausiame dešimtadalyje MAPE {dec(f['dec_first'], 1)} %, vidutinių kainų objektuose ~"
          f"{dec(f['dec_mid'], 1)} %.", "",
          "## 5. Požymių grupių svarba", "",
          "Permutacinė svarba: test rinkinyje sumaišoma viena požymių grupė (arba nuotraukų embedding'ai) ir "
          f"matuojama, kiek padidėja MAPE (bazinis {dec(f['base'])} %).", "", "![](figures/res_05_grupiu_svarba.png)", "",
          "| Grupė | MAPE padidėjimas |", "|---|---|"]
    L += [f"| {k} | +{dec(v)} p. p. |" for k, v in f["groups"].items()]
    L += ["", "## 6. Svarbiausi požymiai", "", "![](figures/res_06_pozymiu_svarba.png)", "",
          "## 7. Nuotraukų objektai ir spalvos, labiausiai lemiantys kainą", "",
          "![](figures/res_07_nuotrauku_pozymiai.png)", "", "| Požymis | MAPE padidėjimas |", "|---|---|"]
    L += [f"| `{k}` | +{dec(v, 3)} p. p. |" for k, v in f["img"].items()]
    L += ["", "Požymių pavadinimai: `clip_<objektas>_max/mean` — didžiausias / vidutinis CLIP panašumas į "
          "užklausą (pvz. *a photo of a private swimming pool*) per objekto nuotraukas; `room_frac_*` — kokia dalis "
          "nuotraukų yra to tipo kambarys; `room_q_*` — kambarių kokybė (modernu vs sena); `col_*` — K-means "
          "spalvų paletės dalys (mėlyna — jūra / baseinas, žalia — sodas, šviesumas, kontrastas)."]
    (HERE / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("  → RESULTS.md")


if __name__ == "__main__":
    main()

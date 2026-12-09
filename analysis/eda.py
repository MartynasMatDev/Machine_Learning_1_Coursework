"""
Duomenų analizė (EDA): grafikai → analysis/figures/eda_*.png, ataskaita → analysis/EDA.md.

    python analysis/eda.py

Naudoja neapdorotą properties.csv (duomenų problemoms parodyti) ir paruoštą
data/processed/base.parquet (po models/prepare.py).
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "models"))
from style import plt, save, titled, BLUE, ORANGE, AQUA, GRAY, LIGHT_GRAY, TEXT2, SEQ   # noqa: E402
from config import RAW_DIR, PROC                                                       # noqa: E402

FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
sp = lambda v: f"{v:,.0f}".replace(",", " ")          # tūkstančių skyriklis — tarpas
dec = lambda v, n=2: f"{v:.{n}f}".replace(".", ",")      # lietuviškas dešimtainis kablelis
fmt_eur = lambda v: f"{dec(v / 1e6, 1)} mln. €" if v >= 1e6 else f"{v / 1e3:.0f} tūkst. €"


def main():
    raw = pd.read_csv(RAW_DIR / "properties.csv", header=None,
                      names=["reference", "location", "price", "title", "bedrooms", "bathrooms",
                             "indoor", "outdoor", "features"])
    raw["price_num"] = pd.to_numeric(raw["price"].astype(str).str.replace(r"[^\d]", "", regex=True), errors="coerce")
    df = pd.read_parquet(PROC / "base.parquet")
    res = df[df["no_bedroom_title"] == 0]
    facts = {}

    # 1. kainų pasiskirstymas
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.logspace(np.log10(df["price"].min()), np.log10(df["price"].max()), 60)
    ax.hist(df["price"], bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    med = df["price"].median()
    ax.axvline(med, color=TEXT2, lw=1, ls="--")
    ax.text(med * 1.08, ax.get_ylim()[1] * 0.92, f"mediana {fmt_eur(med)}", color=TEXT2, fontsize=9)
    ax.set_xlabel("Kaina, € (logaritminė skalė)")
    ax.set_ylabel("Objektų skaičius")
    titled(ax, "Kainų pasiskirstymas", f"{sp(len(df))} objektų; kainos nuo {fmt_eur(df['price'].min())} "
                                       f"iki {fmt_eur(df['price'].max())} — todėl modeliuojama log(kaina)")
    save(fig, FIG / "eda_01_kainu_pasiskirstymas.png")
    facts.update(n=len(df), med=med, pmin=df["price"].min(), pmax=df["price"].max(),
                 skew=float(df["price"].skew()), skew_log=float(np.log(df["price"]).skew()))

    # 2. kaina pagal objekto tipą
    order = df.groupby("type")["price"].median().sort_values().index
    fig, ax = plt.subplots(figsize=(8, 4.6))
    data = [df.loc[df["type"] == t, "price"].values for t in order]
    bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color="white", lw=1.6), whiskerprops=dict(color=GRAY),
                    capprops=dict(color=GRAY), boxprops=dict(facecolor=BLUE, edgecolor=BLUE))
    ax.set_yticks(range(1, len(order) + 1), [f"{t}  (n={len(d)})" for t, d in zip(order, data)])
    ax.set_xscale("log")
    ax.set_xlabel("Kaina, € (log skalė; dėžutė — 25–75 % objektų, be išskirčių)")
    titled(ax, "Kaina pagal objekto tipą", "Tipas išskirtas iš pavadinimo (title)")
    save(fig, FIG / "eda_02_kaina_pagal_tipa.png")

    # 3. kaina už m² populiariausiose vietovėse (gyvenamieji)
    r = res[res["indoor"].notna()].assign(ppm2=lambda d: d["price"] / d["indoor"])
    top = r.groupby("loc1")["ppm2"].agg(["median", "count"]).query("count >= 80").sort_values("median").tail(20)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top["median"], color=BLUE, height=0.7)
    for i, (v, n) in enumerate(zip(top["median"], top["count"])):
        ax.text(v + 60, i, f"{sp(v)} €  (n={n})", va="center", fontsize=8, color=TEXT2)
    ax.set_xlabel("Kainos už m² mediana, €")
    ax.set_xlim(0, top["median"].max() * 1.3)
    ax.grid(axis="y", visible=False)
    titled(ax, "Kaina už m² pagal vietovę", "20 brangiausių vietovių iš turinčių ≥ 80 gyvenamųjų objektų")
    save(fig, FIG / "eda_03_kaina_uz_m2_vietoves.png")
    facts.update(n_loc=df["location"].nunique(), ppm2_med=float(r["ppm2"].median()),
                 loc_top=top.index[-1], loc_top_v=float(top["median"].iloc[-1]))

    # 4. trūkstamos reikšmės
    cols = {"bedrooms": "Miegamieji", "bathrooms": "Vonios", "indoor": "Vidaus plotas", "outdoor": "Išorės plotas",
            "area_built": "Pastato plotas*", "area_plot": "Sklypo plotas*", "description": "Aprašymas"}
    miss = pd.Series({lab: (df[c].isna() | (df[c].astype(str) == "")).mean() * 100 for c, lab in cols.items()})
    miss = miss.sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(miss.index, miss.values, color=BLUE, height=0.65)
    for i, v in enumerate(miss.values):
        ax.text(v + 1, i, f"{v:.1f} %", va="center", fontsize=8, color=TEXT2)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Trūksta, % objektų")
    ax.grid(axis="y", visible=False)
    titled(ax, "Trūkstamos reikšmės", "* po pataisų: sklypo plotas taikomas tik ten, kur jis turi prasmę")
    save(fig, FIG / "eda_04_trukstamos_reiksmes.png")

    # 5. stulpelių poslinkis — miegamųjų laukas objektams be „N Bedroom“ pavadinime
    nb = ~raw["title"].astype(str).str.contains(r"\d+ Bedroom", regex=True)
    hb = ~nb
    fig, ax = plt.subplots(figsize=(8, 3.8))
    b = np.logspace(0, 7, 50)
    ax.hist(pd.to_numeric(raw.loc[hb, "bedrooms"], errors="coerce").clip(lower=1), bins=b, color=BLUE, alpha=0.9,
            label=f"su „N Bedroom“ pavadinime (n={hb.sum()})")
    ax.hist(pd.to_numeric(raw.loc[nb, "bedrooms"], errors="coerce").clip(lower=1), bins=b, color=ORANGE, alpha=0.85,
            label=f"be „N Bedroom“ — sklypai, komercinės ir pan. (n={nb.sum()})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reikšmė CSV „bedrooms“ stulpelyje (log skalė)")
    ax.set_ylabel("Objektų skaičius (log)")
    ax.legend(loc="upper right", fontsize=8)
    titled(ax, "Duomenų klaida: pasislinkę stulpeliai",
           "Objektams be miegamųjų CSV laukai pasislinkę: „miegamųjų“ stulpelyje yra plotas")
    save(fig, FIG / "eda_05_stulpeliu_poslinkis.png")
    facts.update(n_shift=int(nb.sum()), max_bed_raw=float(pd.to_numeric(raw.loc[nb, "bedrooms"], errors="coerce").max()))

    # 6. koreliacija su log(kaina) (Spearman) — gyvenamieji
    num = {"log_area_built": "Pastato plotas", "bedrooms": "Miegamieji", "bathrooms": "Vonios",
           "log_area_plot": "Sklypo plotas", "n_features": "Žymų skaičius", "desc_len": "Aprašymo ilgis",
           "dist_marbella": "Atstumas iki Marbeljos", "dist_coast": "Atstumas iki pakrantės",
           "dist_malaga": "Atstumas iki Malagos", "txt_beach_m": "Iki paplūdimio (iš teksto)"}
    corr = pd.Series({lab: res[c].corr(res["y"], method="spearman") for c, lab in num.items() if c in res}).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(corr.index, corr.values, color=[BLUE if v > 0 else ORANGE for v in corr.values], height=0.65)
    for i, v in enumerate(corr.values):
        ax.text(v + (0.015 if v >= 0 else -0.015), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=8, color=TEXT2)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlim(-0.8, 0.9)
    ax.set_xlabel("Spearman koreliacija su log(kaina)")
    ax.grid(axis="y", visible=False)
    titled(ax, "Skaitinių požymių ryšys su kaina", "Gyvenamieji objektai; mėlyna — teigiamas, oranžinė — neigiamas ryšys")
    save(fig, FIG / "eda_06_koreliacijos.png")
    facts["corr"] = corr

    # 7. `features` žymų įtaka kainai (gyvenamieji, dažnos žymos)
    fcols = [c for c in res if c.startswith("f_") and res[c].sum() >= 300]
    prem = {}
    for c in fcols:
        w, wo = res.loc[res[c] == 1, "price"].median(), res.loc[res[c] == 0, "price"].median()
        prem[c[2:].replace("_", " ")] = (w / wo - 1) * 100
    prem = pd.Series(prem).sort_values()
    sel = pd.concat([prem.head(10), prem.tail(15)])
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(sel.index, sel.values, color=[BLUE if v > 0 else ORANGE for v in sel.values], height=0.7)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("Kainos medianos skirtumas: su žyma vs be jos, %")
    ax.grid(axis="y", visible=False)
    titled(ax, "Žymos, labiausiai susijusios su kaina",
           f"Gyvenamieji objektai; žymos, turinčios ≥ 300 objektų ({len(fcols)} iš 145). Tai sąsaja, ne priežastis")
    save(fig, FIG / "eda_07_zymu_itaka.png")
    facts["prem_top"], facts["prem_low"] = prem.tail(3), prem.head(3)

    # 8. nuotraukų skaičius
    if (PROC / "clip_scores.parquet").exists():
        c = pd.read_parquet(PROC / "clip_scores.parquet", columns=["reference", "n_images"])
        idx = pd.read_json(PROC / "images_index.json", typ="series") if (PROC / "images_index.json").exists() else None
        n_all = idx.map(len) if idx is not None else c.set_index("reference")["n_images"]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.hist(n_all.values, bins=range(0, int(n_all.max()) + 2), color=BLUE, edgecolor="white", linewidth=0.5)
        ax.axvline(16, color=TEXT2, ls="--", lw=1)
        ax.text(16.5, ax.get_ylim()[1] * 0.9, "modeliui naudojamos\npirmos 16", fontsize=8, color=TEXT2, va="top")
        ax.set_xlabel("Nuotraukų skaičius objektui")
        ax.set_ylabel("Objektų skaičius")
        titled(ax, "Nuotraukos", f"{sp(len(n_all))} objektų turi nuotraukų ({len(n_all) / len(df) * 100:.0f} %); "
                                 f"iš viso {sp(n_all.sum())}")
        save(fig, FIG / "eda_08_nuotrauku_skaicius.png")
        facts.update(n_img_obj=len(n_all), n_img=int(n_all.sum()))

    # 9. savivaldybės žemėlapyje
    if "municipality" in df:
        g = df[df["municipality"] != "unknown"].groupby("municipality").agg(
            lat=("geo_lat", "first"), lon=("geo_lon", "first"), n=("price", "size"), med=("price", "median"))
        fig, ax = plt.subplots(figsize=(8, 5))
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("b", plt.get_cmap(SEQ)(np.linspace(0.3, 1.0, 256)))
        sc = ax.scatter(g["lon"], g["lat"], s=np.sqrt(g["n"]) * 9, c=np.log10(g["med"]), cmap=cmap,
                        edgecolor="white", linewidth=1.0, vmin=5, vmax=6.5)
        offs = {"Mijas": (-60, 28), "Fuengirola": (-10, -40), "Benalmadena": (30, 38), "Malaga": (0, 26),
                "Marbella": (0, -40), "Benahavis": (-20, 32), "Estepona": (10, -38), "Manilva": (-10, -34),
                "Casares": (-45, 18)}
        for m, row in g.sort_values("n").tail(9).iterrows():           # pavadinimai su nuorodos linija
            ax.annotate(m, (row["lon"], row["lat"]), xytext=offs.get(m, (0, 20)), textcoords="offset points",
                        ha="center", va="center", fontsize=8, color=TEXT2,
                        arrowprops=dict(arrowstyle="-", color=GRAY, lw=0.7, shrinkA=2, shrinkB=4))
        cb = fig.colorbar(sc, ax=ax, shrink=0.8)
        cb.set_ticks([5, 5.5, 6, 6.5], labels=["100 tūkst.", "316 tūkst.", "1 mln.", "3,2 mln."])
        cb.set_label("Kainos mediana, €", color=TEXT2)
        ax.set_xlabel("Ilguma")
        ax.set_ylabel("Platuma")
        titled(ax, "Savivaldybės: kiekis ir kainos lygis",
               "Taško dydis — objektų skaičius, spalva — kainos mediana (koordinatės — GeoNames)")
        save(fig, FIG / "eda_09_savivaldybes.png")
        facts["muni_share"] = float(df["geo_lat"].notna().mean())

    # 10. plotas vs kaina
    rr = res[res["area_built"].notna()]
    fig, ax = plt.subplots(figsize=(7, 5))
    hb_ = ax.hexbin(rr["area_built"], rr["price"], gridsize=45, xscale="log", yscale="log", cmap=SEQ, mincnt=1,
                    linewidths=0.2)
    fig.colorbar(hb_, ax=ax, shrink=0.8).set_label("Objektų skaičius", color=TEXT2)
    ax.set_xlabel("Pastato plotas, m² (log)")
    ax.set_ylabel("Kaina, € (log)")
    titled(ax, "Pastato plotas ir kaina", f"Gyvenamieji objektai; Spearman ρ = "
                                          f"{rr['area_built'].corr(rr['price'], method='spearman'):.2f}")
    save(fig, FIG / "eda_10_plotas_ir_kaina.png")

    write_report(df, res, facts)


def write_report(df, res, f):
    types = df["type"].value_counts()
    corr = f["corr"]
    md = f"""# Duomenų analizė (EDA)

Sugeneruota `python analysis/eda.py`. Duomenys: *Real Estate Southern Spain 2024* (Zenodo), po valymo
**{sp(f['n'])} objektų**, {f['n_loc']} vietovės (beveik visos — Costa del Sol).

## Pagrindinės išvados

1. **Kainos labai asimetriškos** — nuo {fmt_eur(f['pmin'])} iki {fmt_eur(f['pmax'])}, mediana {fmt_eur(f['med'])}
   (asimetrijos koeficientas {dec(f['skew'], 1)}; po logaritmavimo {dec(f['skew_log'])}). Todėl modeliuojama `log(kaina)`,
   o pagrindinė metrika — santykinė paklaida MAPE.
2. **Duomenų klaida:** {sp(f['n_shift'])} objektų be „N Bedroom“ pavadinime (sklypai, komercinės patalpos, studijos)
   CSV faile turi **pasislinkusius stulpelius** — „miegamųjų“ lauke įrašytas plotas (iki {sp(f['max_bed_raw'])}).
   `models/prepare.py` tai atstato; sklypams vienintelis skaičius traktuojamas kaip *sklypo*, ne pastato plotas.
3. **Tipai:** {', '.join(f'{t} {sp(n)}' for t, n in types.items())}. Sklypai ir komercinės patalpos — mažuma, bet jų
   kainos sklaida didžiausia (žr. 2 pav.).
4. **Vieta lemia daug:** gyvenamųjų objektų kainos už m² mediana {sp(f['ppm2_med'])} €, o brangiausioje vietovėje
   ({f['loc_top']}) — {sp(f['loc_top_v'])} €/m².
5. **Stipriausi skaitiniai požymiai** (Spearman su log kaina): {', '.join(f'{k.lower()} {dec(v)}' for k, v in corr.sort_values(key=abs).tail(4)[::-1].items())}.
6. **Žymos:** labiausiai su aukštesne kaina susijusios {', '.join(f'„{k}“ (+{v:.0f} %)' for k, v in f['prem_top'][::-1].items())};
   su žemesne — {', '.join(f'„{k}“ ({v:.0f} %)' for k, v in f['prem_low'].items())}.
7. **Nuotraukos:** {sp(f.get('n_img_obj', 0))} objektų turi nuotraukų (iš viso {sp(f.get('n_img', 0))}); modeliui imamos pirmos 16.
8. **Geografija:** {dec(f.get('muni_share', 0) * 100, 1)} % objektų priskirti savivaldybei su koordinatėmis (GeoNames).

## Grafikai

**1. Kainų pasiskirstymas** — log skalėje beveik simetriškas, todėl modeliuojama log(kaina).

![](figures/eda_01_kainu_pasiskirstymas.png)

**2. Kaina pagal tipą** — vilos brangiausios; sklypų, komercinių ir „other“ sklaida didžiausia.

![](figures/eda_02_kaina_pagal_tipa.png)

**3. Kaina už m² pagal vietovę** — Golden Mile ir Puerto Banús beveik dvigubai brangesni už vidurkį.

![](figures/eda_03_kaina_uz_m2_vietoves.png)

**4. Trūkstamos reikšmės** — išorės plotas dažnai nenurodytas; trūkstami plotai dalinai užpildomi iš aprašymų.

![](figures/eda_04_trukstamos_reiksmes.png)

**5. Duomenų klaida** — objektams be miegamųjų „bedrooms“ stulpelyje yra plotas (oranžinė), todėl reikėjo pataisos.

![](figures/eda_05_stulpeliu_poslinkis.png)

**6. Skaitinių požymių ryšys su kaina** — plotas ir kambarių skaičius stipriausi; arčiau Marbeljos — brangiau.

![](figures/eda_06_koreliacijos.png)

**7. Žymų sąsaja su kaina** — prabangos žymos (baseinas, žaidimų kambarys, „domotics“) siejasi su kelis kartus didesne kaina.

![](figures/eda_07_zymu_itaka.png)

**8. Nuotraukų skaičius** — dauguma objektų turi 20–30 nuotraukų.

![](figures/eda_08_nuotrauku_skaicius.png)

**9. Savivaldybės** — didžiausia pasiūla Marbelloje, Esteponoje, Mijas; brangiausia Benahavís ir Marbella.

![](figures/eda_09_savivaldybes.png)

**10. Plotas ir kaina** — beveik tiesinis ryšys log–log skalėje, bet su didele sklaida (vieta, būklė, vaizdas).

![](figures/eda_10_plotas_ir_kaina.png)
"""
    (HERE / "EDA.md").write_text(md, encoding="utf-8")
    print("  →", "EDA.md")


if __name__ == "__main__":
    main()

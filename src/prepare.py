"""
Lentelės duomenų valymas, požymiai, dublikatų grupės ir fold'ai.
    python src/prepare.py
Rezultatas: data/processed/base.parquet
"""
from __future__ import annotations
import os, re, sys, tarfile
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAW, PROC, SEED, N_FOLDS, TEST_FRAC

TYPE_PATTERNS = [
    ("penthouse", r"penthouse"), ("duplex", r"duplex"), ("studio", r"studio"),
    ("townhouse", r"town ?house|terraced|semi.?detached|bungalow"),
    ("finca", r"finca|cortijo|country|rural|farm"),
    ("parking", r"parking|garage|storage"), ("plot", r"\bplot\b|\bland\b"), ("commercial", r"commercial|business|hotel|restaurant|shop|office"),
    ("villa", r"villa|detached|chalet|house"), ("apartment", r"apartment|flat|ground floor|middle floor|top floor"),
]


def obj_type(title: str) -> str:
    t = str(title).lower()
    for name, pat in TYPE_PATTERNS:
        if re.search(pat, t):
            return name
    return "other"


def load_descriptions() -> pd.Series:
    src = RAW / "descriptions.tar.gz"
    if not src.exists():
        return pd.Series(dtype=str)
    d = {}
    with tarfile.open(src, "r:gz") as tf:
        for m in tf:
            if m.isfile():
                ref = os.path.splitext(os.path.basename(m.name))[0]
                d[ref] = tf.extractfile(m).read().decode("utf-8", "ignore")
    return pd.Series(d, name="description")


TEXT_FLAGS = {
    "txt_sea_view": r"sea views?|views? (of|to|over) the sea|panoramic sea",
    "txt_frontline": r"front ?line|beachfront|first line",
    "txt_beach_walk": r"walking distance (to|from) the beach|steps (from|to) the beach",
    "txt_renovated": r"renovated|refurbished|brand new|newly built|new build",
    "txt_to_reform": r"to reform|needs? (some )?(renovation|updating|work)|to renovate",
    "txt_gated": r"gated|24 ?h(our)? security",
    "txt_golf": r"golf",
    "txt_luxury": r"luxur|exclusive|prestigious|high.end|stunning",
    "txt_investment": r"investment|rental income|tourist licen",
    "txt_mountain": r"mountain views?",
    "txt_elevator": r"\blift\b|elevator",
}


def main():
    # CSV be antraštės (readme.txt): reference, location, price, title, bedrooms, bathrooms, indoor, outdoor, features
    df = pd.read_csv(RAW / "properties.csv", header=None,
                     names=["reference", "location", "price", "title", "bedrooms", "bathrooms",
                            "indoor", "outdoor", "features"])
    print("eilučių:", len(df))
    df["reference"] = df["reference"].astype(str)
    df["price"] = df["price"].astype(str).str.replace(r"[^\d]", "", regex=True)
    for c in ("price", "bedrooms", "bathrooms", "indoor", "outdoor"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Pataisa: objektuose be „N Bedroom“ pavadinime (sklypai, komercinės patalpos, studijos)
    # CSV laukai pasislinkę: trūksta miegamųjų (ir dažnai vonios kambarių) reikšmių.
    hb = df["title"].astype(str).str.contains(r"\d+ Bedroom", regex=True)
    a, b, c = df["bedrooms"].copy(), df["bathrooms"].copy(), df["indoor"].copy()
    nb = ~hb
    small = nb & a.le(10) & b.ge(15)            # pvz. studija: 1 vonia, 26 m²
    df.loc[nb, ["bedrooms", "bathrooms", "indoor", "outdoor"]] = np.nan
    df.loc[nb, "bedrooms"] = 0
    df.loc[small, "bathrooms"] = a[small]
    df.loc[small, "indoor"] = b[small]
    df.loc[small, "outdoor"] = c[small]
    big = nb & ~small
    df.loc[big, "indoor"] = a[big]
    df.loc[big, "outdoor"] = b[big]
    df["no_bedroom_title"] = nb.astype(int)
    print(f"pataisyta pasislinkusių eilučių: {nb.sum()} (iš jų 'studija' tipo: {small.sum()})")

    n0 = len(df)
    df = df[df["price"].notna() & (df["price"] >= 10_000)]
    df = df.drop_duplicates("reference")
    print(f"pašalinta eilučių (kaina / ref dublikatai): {n0 - len(df)}")

    # --- tipas, vieta
    df["type"] = df["title"].map(obj_type)
    df["title_kind"] = df["title"].astype(str).str.replace(r"^\d+ Bedroom ", "", regex=True).str.strip()
    df["location"] = df["location"].fillna("unknown").astype(str).str.strip()
    parts = df["location"].str.split(",")
    df["loc1"] = parts.str[0].str.strip()
    df["loc2"] = parts.str[-1].str.strip()

    # --- skaitiniai
    df.loc[df["indoor"] <= 0, "indoor"] = np.nan
    df.loc[df["outdoor"] < 0, "outdoor"] = np.nan
    df["log_indoor"] = np.log1p(df["indoor"])
    df["log_outdoor"] = np.log1p(df["outdoor"])
    df["bath_per_bed"] = df["bathrooms"] / df["bedrooms"].replace(0, np.nan)
    df["indoor_per_bed"] = df["indoor"] / df["bedrooms"].replace(0, np.nan)
    df["out_to_in"] = df["outdoor"] / df["indoor"]
    df["y"] = np.log(df["price"])

    # --- features multi-hot
    feats = df["features"].fillna("").astype(str).str.split("|")
    feats = feats.map(lambda l: [x.strip().lower() for x in l if x.strip()])
    df["n_features"] = feats.map(len)
    vc = pd.Series([x for l in feats for x in l]).value_counts()
    keep = vc[vc >= 30].index
    print(f"features žymų: {len(vc)}, paliekama (>=30): {len(keep)}")
    fcols = {}
    for k in keep:
        col = "f_" + re.sub(r"[^a-z0-9]+", "_", k).strip("_")[:40]
        fcols[col] = feats.map(lambda l, k=k: int(k in l))
    df = pd.concat([df, pd.DataFrame(fcols, index=df.index)], axis=1)

    # --- aprašymai
    desc = load_descriptions()
    if len(desc):
        df["description"] = df["reference"].map(desc).fillna("")
        low = df["description"].str.lower()
        for k, pat in TEXT_FLAGS.items():
            df[k] = low.str.contains(pat, regex=True).astype(int)
        df["desc_len"] = low.str.len()
        m2 = low.str.extract(r"plot (?:of |size )?(?:approx\.? )?([\d.,]+) ?m")[0]
        df["txt_plot_m2"] = pd.to_numeric(m2.str.replace(r"[.,]", "", regex=True), errors="coerce")
        print("aprašymų rasta:", (df["description"] != "").sum())
    else:
        df["description"] = ""

    # --- dublikatų grupės (ta pati vieta + plotai + kambariai + ~kaina)
    key = (df["location"] + "|" + df["indoor"].round(0).astype(str) + "|" + df["outdoor"].round(0).astype(str)
           + "|" + df["bedrooms"].astype(str) + "|" + df["bathrooms"].astype(str) + "|" + (df["y"] * 20).round().astype(str))
    df["dup_group"] = pd.factorize(key)[0]
    print("dublikatų grupių su >1 objektu:", (df["dup_group"].value_counts() > 1).sum(),
          "objektų jose:", df["dup_group"].map(df["dup_group"].value_counts()).gt(1).sum())

    # --- test split pagal grupes + fold'ai
    rng = np.random.default_rng(SEED)
    groups = df["dup_group"].unique()
    rng.shuffle(groups)
    gtest = set(groups[: int(len(groups) * TEST_FRAC)])
    df["is_test"] = df["dup_group"].isin(gtest)
    from sklearn.model_selection import GroupKFold
    df["fold"] = -1
    tr = df[~df["is_test"]].copy()
    tr = tr.sample(frac=1, random_state=SEED)
    for k, (_, va) in enumerate(GroupKFold(N_FOLDS).split(tr, groups=tr["dup_group"])):
        df.loc[tr.index[va], "fold"] = k
    print(df["fold"].value_counts().sort_index().to_dict(), "test:", df["is_test"].sum())
    df.reset_index(drop=True).to_parquet(PROC / "base.parquet")
    print("išsaugota", PROC / "base.parquet", df.shape)


if __name__ == "__main__":
    main()

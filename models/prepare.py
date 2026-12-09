"""
Lentelės duomenų valymas, požymiai, dublikatų grupės ir fold'ai.
    python models/prepare.py
Rezultatas: data/processed/base.parquet
"""
from __future__ import annotations
import json, os, re, sys, tarfile, warnings
warnings.filterwarnings("ignore", "This pattern")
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
    "txt_new_dev": r"new development|off.plan|under construction|key.ready|brand new|newly built",
    "txt_bank": r"bank repossession|repossessed|distressed|bank sale",
    "txt_reduced": r"price reduced|reduced price|urgent sale|motivated seller|bargain|below market",
    "txt_licence": r"building licen[cs]e|project approved|planning permission|building permit|licen[cs]e approved",
    "txt_ruin": r"\bruin\b|to demolish|renovation project|needs? complete",
    "txt_panoramic": r"panoramic",
    "txt_walk": r"walking distance",
    "txt_private_pool": r"private (swimming )?pool|infinity pool|own pool",
    "txt_heated": r"heated pool|underfloor heating",
    "txt_smart": r"home automation|smart home|domotic",
    "txt_amenities": r"home cinema|wine cellar|\bspa\b|sauna|gym",
    "txt_garage": r"garage",
    "txt_guest": r"guest (apartment|house)|staff (quarters|accommodation)",
    "txt_penthouse": r"penthouse",
    "txt_corner": r"corner (unit|apartment|plot)",
    "txt_rented": r"currently rented|tenant|rental guarantee",
    "txt_lease": r"leasehold|lease of|transfer of (?:the )?(?:business|lease)|traspaso|key money|monthly rent|business for sale|going concern|rental of the premises",
    "txt_rustic": r"rustic|rural land|agricultural|olive (?:trees|grove)|non.buildable|not buildable|farm ?land|country land",
    "txt_buildable": r"buildable|urban plot|building plot|build (?:a|your)|licen[cs]e to build|build up to",
}

NUM_PATTERNS = {   # skaičius prieš m² / m po raktinio žodžio
    "txt_plot_m2": r"plot (?:of |size )?(?:of )?(?:approx\.?(?:imately)? )?([\d.,]+) ?(?:m2|m²|sqm|square)",
    "txt_built_m2": r"built (?:area |size )?(?:of )?(?:approx\.?(?:imately)? )?([\d.,]+) ?(?:m2|m²|sqm|square)",
    "txt_terrace_m2": r"terraces? (?:of )?(?:approx\.?(?:imately)? )?([\d.,]+) ?(?:m2|m²|sqm|square)",
}


def _num(s: pd.Series) -> pd.Series:
    s = s.str.replace(r"[.,](?=\d{3}\b)", "", regex=True).str.replace(",", ".")
    return pd.to_numeric(s, errors="coerce")


RAW_COLS = ["reference", "location", "price", "title", "bedrooms", "bathrooms", "indoor", "outdoor", "features"]
HAS_BEDROOM = r"\d+ Bedroom"


def fix_column_shift(df: pd.DataFrame) -> pd.DataFrame:
    """Pataisa (tik neapdorotam CSV): objektuose be „N Bedroom“ pavadinime (sklypai, komercinės patalpos,
    studijos) CSV laukai pasislinkę — trūksta miegamųjų (ir dažnai vonios kambarių) reikšmių."""
    hb = df["title"].map(str).str.contains(HAS_BEDROOM, regex=True)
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
    return df


def parse_tags(features: pd.Series) -> pd.Series:
    feats = features.fillna("").map(str).str.split("|")
    return feats.map(lambda l: [x.strip().lower() for x in l if x.strip()])


def tag_vocabulary(features: pd.Series, min_count: int = 30) -> dict:
    """`features` žymos, pasitaikančios ≥ min_count kartų → stulpelio pavadinimas (tvarka kaip mokyme)."""
    feats = parse_tags(features)
    vc = pd.Series([x for l in feats for x in l]).value_counts()
    keep = vc[vc >= min_count].index
    print(f"features žymų: {len(vc)}, paliekama (>={min_count}): {len(keep)}")
    return {k: "f_" + re.sub(r"[^a-z0-9]+", "_", k).strip("_")[:40] for k in keep}


def row_features(df: pd.DataFrame, tag_vocab: dict, descriptions: pd.Series | None) -> pd.DataFrame:
    """Eilutės lygio požymiai (be tikslo). Naudojama ir mokyme (prepare.main), ir prognozėje (predict.py).
    df: reference, location, title, bedrooms, bathrooms, indoor, outdoor, features, no_bedroom_title [, price]."""
    df = df.copy()
    # --- tipas, vieta
    df["type"] = df["title"].map(obj_type)
    df["title_kind"] = df["title"].map(str).str.replace(r"^\d+ Bedroom ", "", regex=True).str.strip()
    df["location"] = df["location"].fillna("unknown").map(str).str.strip()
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
    if "price" in df:
        df["y"] = np.log(df["price"])

    # --- features multi-hot (žodynas — iš mokymo duomenų)
    feats = parse_tags(df["features"])
    df["n_features"] = feats.map(len)
    fcols = {col: feats.map(lambda l, k=k: int(k in l)) for k, col in tag_vocab.items()}
    df = pd.concat([df, pd.DataFrame(fcols, index=df.index)], axis=1)

    # --- aprašymai
    if descriptions is not None and len(descriptions):
        df["description"] = descriptions.reindex(df.index).fillna("").map(str)
        low = df["description"].str.lower()
        for k, pat in TEXT_FLAGS.items():
            df[k] = low.str.contains(pat, regex=True).astype(int)
        df["desc_len"] = low.str.len()
        for k, pat in NUM_PATTERNS.items():
            v = _num(low.str.extract(pat)[0])
            df[k] = v.where(v.between(5, 1_000_000))
        # atstumas iki paplūdimio (m)
        bm = low.str.extract(r"(\d+(?:[.,]\d+)?) ?(m|meters|metres|km|kilometers|kilometres|minutes?)\b[^.]{0,25}?(?:from|to) the beach")
        val = pd.to_numeric(bm[0].str.replace(",", "."), errors="coerce")
        unit = bm[1].fillna("")
        df["txt_beach_m"] = np.where(unit.str.startswith("k"), val * 1000,
                                     np.where(unit.str.startswith("min"), val * 80, val))
        yr = pd.to_numeric(low.str.extract(r"(?:built|constructed|completed) in ((?:19|20)\d\d)")[0], errors="coerce")
        df["txt_year"] = yr.where(yr.between(1900, 2027))
    else:
        df["description"] = ""

    # --- plotų semantika: pastato ir sklypo plotas atskirai.
    # Sklypams / žemei vienintelis skaičius yra SKLYPO plotas (anksčiau jis buvo traktuojamas kaip pastato).
    land = df["title_kind"].str.contains(r"^(?:Plot|Land|Farm|Finca|Country)", regex=True) & (df["no_bedroom_title"] == 1)
    df["is_land"] = land.astype(int)
    df["area_built"] = df["indoor"].where(~land | df["outdoor"].notna())
    df["area_plot"] = df["outdoor"].where(df["outdoor"].notna(), df["indoor"].where(land))
    if "txt_built_m2" in df:                                   # trūkstami plotai iš aprašymo
        df["area_built"] = df["area_built"].fillna(df["txt_built_m2"].where(~land))
        df["area_plot"] = df["area_plot"].fillna(df["txt_plot_m2"])
    df["area_main"] = df["area_built"].where(df["area_built"].notna() & ~land, df["area_plot"])
    for c in ("area_built", "area_plot", "area_main"):
        df[f"log_{c}"] = np.log1p(df[c])
    df["plot_to_built"] = df["area_plot"] / df["area_built"]

    # --- geografija (savivaldybės lygio koordinatės, žr. geo.py)
    try:
        from geo import geo_features
        df = pd.concat([df, geo_features(df["loc1"])], axis=1)
    except ImportError:
        print("geo: paketas reverse_geocoder neįdiegtas — praleidžiama")
    return df


def main():
    # CSV be antraštės (readme.txt): reference, location, price, title, bedrooms, bathrooms, indoor, outdoor, features
    df = pd.read_csv(RAW / "properties.csv", header=None, names=RAW_COLS)
    print("eilučių:", len(df))
    df["reference"] = df["reference"].map(str)
    df["price"] = df["price"].map(str).str.replace(r"[^\d]", "", regex=True)
    for c in ("price", "bedrooms", "bathrooms", "indoor", "outdoor"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = fix_column_shift(df)

    n0 = len(df)
    df = df[df["price"].notna() & (df["price"] >= 10_000)]
    df = df.drop_duplicates("reference")
    print(f"pašalinta eilučių (kaina / ref dublikatai): {n0 - len(df)}")

    vocab = tag_vocabulary(df["features"])
    (PROC / "feature_tags.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=1), encoding="utf-8")
    desc = load_descriptions()
    df = row_features(df, vocab, df["reference"].map(desc) if len(desc) else None)
    if len(desc):
        print("aprašymų rasta:", (df["description"] != "").sum())
    if "geo_lat" in df:
        print("geo: savivaldybė rasta", df["geo_lat"].notna().mean().round(3), "objektų")

    # --- triukšmo žymė: akivaizdžiai neįtikėtini įrašai (šalinami TIK iš mokymo, test nekeičiamas)
    ppm2 = df["price"] / df["indoor"]
    resid = df["no_bedroom_title"] == 0
    df["noise"] = ((resid & (df["price"] < 30_000))
                   | (resid & df["indoor"].notna() & ((ppm2 < 250) | (ppm2 > 40_000)))
                   | (df["bedrooms"] > 30) | (df["bathrooms"] > 30)).astype(int)
    print("triukšmo žymė:", df["noise"].sum(), "objektų")

    # --- dublikatų grupės (ta pati vieta + plotai + kambariai + ~kaina)
    key = (df["location"] + "|" + df["indoor"].round(0).map(str) + "|" + df["outdoor"].round(0).map(str)
           + "|" + df["bedrooms"].map(str) + "|" + df["bathrooms"].map(str) + "|" + (df["y"] * 20).round().map(str))
    df["dup_group"] = pd.factorize(key)[0]
    print("dublikatų grupių su >1 objektu:", (df["dup_group"].value_counts() > 1).sum(),
          "objektų jose:", df["dup_group"].map(df["dup_group"].value_counts()).gt(1).sum())

    # --- test split pagal grupes + fold'ai
    rng = np.random.default_rng(SEED)
    groups = df["dup_group"].unique()
    rng.shuffle(groups)
    gtest = set(groups[: int(len(groups) * TEST_FRAC)])
    df["is_test"] = df["dup_group"].isin(gtest)
    # Grupiniai fold'ai (savas deterministinis algoritmas — sklearn GroupKFold skiriasi tarp versijų):
    # grupės sumaišomos, rikiuojamos pagal dydį ir po vieną priskiriamos mažiausiam fold'ui.
    df["fold"] = -1
    tr_groups = df.loc[~df["is_test"], "dup_group"]
    sizes = tr_groups.value_counts()
    order = rng.permutation(np.sort(sizes.index.values))     # rikiuota — nepriklauso nuo pandas versijos
    order = sorted(order, key=lambda g: -sizes[g])          # stabilus rikiavimas
    load = np.zeros(N_FOLDS, int)
    g2f = {}
    for g in order:
        k = int(np.argmin(load))
        g2f[g] = k
        load[k] += sizes[g]
    df.loc[~df["is_test"], "fold"] = tr_groups.map(g2f).values
    print(df["fold"].value_counts().sort_index().to_dict(), "test:", df["is_test"].sum())
    df.reset_index(drop=True).to_parquet(PROC / "base.parquet")
    print("išsaugota", PROC / "base.parquet", df.shape)


if __name__ == "__main__":
    main()

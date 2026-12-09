"""
Neuroninio tinklo įvesties požymiai (lentelė + tekstas + nuotraukos).

  load_all()        base.parquet + nuotraukų požymiai (CLIP objektai / kambariai / kokybė, spalvų paletė)
                    + TF-IDF → SVD aprašymų komponentės
  FoldFeatures      vietovių target encoding (vidutinė log-kaina, kaina už m², sklaida) — skaičiuojama
                    tik iš train dalies; train eilutėms — vidiniais fold'ais (be nutekėjimo)
  build / build_va  galutinės požymių lentelės

Jokių kitų modelių (medžių, Ridge, KNN) — tik statistikos ir dekompozicijos, kurias toliau naudoja tinklas.
"""
from __future__ import annotations
import os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, SEED, N_FOLDS

PREDS = PROC / "preds"
PREDS.mkdir(exist_ok=True)

CAT_BASE = ["type", "title_kind", "loc1", "location"]
NUM_BASE = ["bedrooms", "bathrooms", "indoor", "outdoor", "log_indoor", "log_outdoor",
            "bath_per_bed", "indoor_per_bed", "out_to_in", "n_features", "no_bedroom_title",
            "is_land", "area_built", "area_plot", "log_area_built", "log_area_plot", "log_area_main", "plot_to_built"]
GEO_COLS = ["geo_lat", "geo_lon", "dist_marbella", "dist_malaga", "dist_coast", "is_subarea"]
N_SVD = 32

# požymių grupės
TAB = {"cat", "feat", "loc", "text", "svd", "geo"}      # lentelė + aprašymas
IMG = {"clip", "colors"}                               # nuotraukos (objektai, kambariai, kokybė, paletė)
ALL = TAB | IMG


# ---------------------------------------------------------------- duomenys
TEXT_MODELS: dict = {}     # apmokytas TF-IDF vektorizatorius ir SVD (naudoja predict.py)


def _text_svd(df: pd.DataFrame):
    """TF-IDF (1–2 gramos) → 32 SVD komponentės. Mokoma tik ant ne-test eilučių (tikslas nenaudojamas)."""
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    cache = PROC / "text_tfidf.joblib"
    if cache.exists():
        c = joblib.load(cache)
        if c["n"] == len(df) and (c["refs"] == df["reference"].values).all() and "vec" in c:
            TEXT_MODELS.update(vec=c["vec"], svd=c["svd_model"])
            return c["svd"]
    docs = df["description"].fillna("").values
    fit_mask = ~df["is_test"].values
    vec = TfidfVectorizer(min_df=5, max_df=0.6, ngram_range=(1, 2), max_features=60000,
                          sublinear_tf=True, strip_accents="unicode")
    vec.fit(docs[fit_mask])
    X = vec.transform(docs).tocsr().astype(np.float32)
    svd = TruncatedSVD(N_SVD, random_state=SEED).fit(X[fit_mask])
    S = svd.transform(X).astype(np.float32)
    joblib.dump({"n": len(df), "refs": df["reference"].values, "X": X, "svd": S, "vec": vec, "svd_model": svd},
                cache)
    TEXT_MODELS.update(vec=vec, svd=svd)
    return S


def load_all() -> pd.DataFrame:
    df = pd.read_parquet(PROC / "base.parquet")
    for name in ("colors.parquet", "clip_scores.parquet"):
        p = PROC / name
        if p.exists():
            df = df.merge(pd.read_parquet(p), on="reference", how="left")
    if "description" in df and df["description"].str.len().gt(0).any():
        S = _text_svd(df)
        df = pd.concat([df, pd.DataFrame(S, columns=[f"svd_{i}" for i in range(N_SVD)], index=df.index)], axis=1)
    return df


def metrics(y_log: np.ndarray, p_log: np.ndarray) -> dict:
    y, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(p - y) / y
    ss = lambda a, b: 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    return dict(MAPE=100 * ape.mean(), MdAPE=100 * np.median(ape), MAE=np.abs(p - y).mean(),
                RMSE_log=np.sqrt(((p_log - y_log) ** 2).mean()), R2_log=ss(y_log, p_log), R2=ss(y, p))


# ---------------------------------------------------------------- vietovių kodavimai
class FoldFeatures:
    """fit ant train eilučių, transform bet kurioms. Train eilutėms — vidiniai fold'ai."""

    def __init__(self, opts: set):
        self.opts = opts

    @staticmethod
    def _te(tr: pd.DataFrame, ap: pd.DataFrame, col: str, target: str, m: float = 20):
        """Target encoding su glodinimu."""
        g = tr.groupby(col)[target].agg(["mean", "count"])
        glob = tr[target].mean()
        enc = (g["mean"] * g["count"] + glob * m) / (g["count"] + m)
        return ap[col].map(enc).fillna(glob).values, ap[col].map(g["count"]).fillna(0).values

    def block(self, tr: pd.DataFrame, ap: pd.DataFrame) -> pd.DataFrame:
        """Požymiai eilutėms `ap`, apskaičiuoti tik iš `tr`."""
        out = pd.DataFrame(index=ap.index)
        area = "area_main"                                       # sklypams — sklypo plotas
        tr = tr.assign(ppm2=tr["y"] - np.log(tr[area]))
        geo = "geo" in self.opts and "municipality" in tr
        for c in ["location", "loc1", "loc2"] + (["municipality"] if geo else []):
            out[f"te_{c}"], out[f"cnt_{c}"] = self._te(tr, ap, c, "y")
            out[f"ppm2_{c}"], _ = self._te(tr[tr["ppm2"].notna()], ap, c, "ppm2")
        out["te_type_loc2"], _ = self._te(tr.assign(tl=tr["type"] + tr["loc2"]),
                                          ap.assign(tl=ap["type"] + ap["loc2"]), "tl", "y")
        out["est_from_ppm2"] = out["ppm2_location"] + np.log(ap[area])
        if geo:                                                  # objekto rūšis × savivaldybė
            k = lambda d: d["title_kind"] + "|" + d["municipality"]
            tp = tr[tr["ppm2"].notna()]
            out["te_kind_muni"], _ = self._te(tr.assign(km=k(tr)), ap.assign(km=k(ap)), "km", "y", m=10)
            out["ppm2_kind_muni"], _ = self._te(tp.assign(km=k(tp)), ap.assign(km=k(ap)), "km", "ppm2", m=10)
        g = tr.groupby("location")["y"]                          # vietovės kainų sklaida
        out["loc_y_std"] = ap["location"].map(g.std()).values
        out["loc_y_q25"] = ap["location"].map(g.quantile(0.25)).values
        out["loc_y_q75"] = ap["location"].map(g.quantile(0.75)).values
        return out

    def fit_transform(self, tr: pd.DataFrame, va: pd.DataFrame):
        inner = (tr["dup_group"].values * 7919) % N_FOLDS       # vidiniai fold'ai train eilutėms
        parts = [self.block(tr[inner != k], tr[inner == k]) for k in range(N_FOLDS)]
        return pd.concat(parts).loc[tr.index], self.block(tr, va)


# ---------------------------------------------------------------- požymių lentelės
def static_cols(df: pd.DataFrame, opts: set) -> list[str]:
    cols = [c for c in NUM_BASE if c in df]
    if "feat" in opts:
        cols += [c for c in df if c.startswith("f_")]
    if "text" in opts:
        cols += [c for c in df if c.startswith("txt_")] + (["desc_len"] if "desc_len" in df else [])
    if "svd" in opts:
        cols += [c for c in df if c.startswith("svd_")]
    if "geo" in opts:
        cols += [c for c in GEO_COLS if c in df]
    if "colors" in opts:
        cols += [c for c in df if c.startswith("col_")]
    if "clip" in opts:
        cols += [c for c in df if c.startswith(("clip_", "room_"))] + (["n_images"] if "n_images" in df else [])
    return cols


def cat_cols_for(df, opts):
    if "cat" not in opts:
        return []
    return CAT_BASE + (["municipality"] if "geo" in opts and "municipality" in df else [])


def build(df, tr_idx, va_idx, opts):
    """Mokymo (vidiniai fold'ai) ir validacijos požymiai."""
    tr, va = df.loc[tr_idx], df.loc[va_idx]
    cols, cc = static_cols(df, opts), cat_cols_for(df, opts)
    Xtr = tr[cols + cc].reset_index(drop=True)
    Xva = va[cols + cc].reset_index(drop=True)
    if "loc" in opts:
        ftr, fva = FoldFeatures(opts).fit_transform(tr, va)
        Xtr = pd.concat([Xtr, ftr.reset_index(drop=True)], axis=1)
        Xva = pd.concat([Xva, fva.reset_index(drop=True)], axis=1)
    return Xtr, Xva, cc


def build_va(df, tr_idx, va_idx, opts):
    """Tik naujų (va_idx) eilučių požymiai — tas pats kaip build() Xva (naudoja predict.py)."""
    tr, va = df.loc[tr_idx], df.loc[va_idx]
    cols, cc = static_cols(df, opts), cat_cols_for(df, opts)
    Xva = va[cols + cc].reset_index(drop=True)
    if "loc" in opts:
        Xva = pd.concat([Xva, FoldFeatures(opts).block(tr, va).reset_index(drop=True)], axis=1)
    return Xva, cc


# ---------------------------------------------------------------- normalizavimas tinklui
class Prep:
    """Kategorijos → indeksai, skaičiai → mediana + trūkumo žymės + QuantileTransformer (fit tik ant train)."""

    def fit(self, X: pd.DataFrame, cat_cols):
        from sklearn.preprocessing import QuantileTransformer
        self.cat = list(cat_cols)
        self.num = [c for c in X if c not in self.cat]
        Xn = X[self.num].replace([np.inf, -np.inf], np.nan).astype(float)
        self.med = Xn.median()
        self.miss = [c for c in self.num if Xn[c].isna().any()]
        self.qt = QuantileTransformer(n_quantiles=min(1000, len(X)), output_distribution="normal",
                                      subsample=10**9, random_state=SEED).fit(Xn.fillna(self.med))
        self.vocab = {c: {v: i + 1 for i, v in enumerate(pd.unique(X[c].map(str)))} for c in self.cat}
        return self

    def transform(self, X: pd.DataFrame):
        Xn = X[self.num].replace([np.inf, -np.inf], np.nan).astype(float)
        num = self.qt.transform(Xn.fillna(self.med)).astype(np.float32)
        miss = Xn[self.miss].isna().values.astype(np.float32)
        cats = np.stack([X[c].map(str).map(self.vocab[c]).fillna(0).astype(int).values for c in self.cat], 1) \
            if self.cat else np.zeros((len(X), 0), int)
        return np.hstack([num, miss]), cats

    def card(self):
        return [len(self.vocab[c]) + 1 for c in self.cat]

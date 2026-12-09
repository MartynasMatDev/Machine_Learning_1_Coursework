"""
Bendras CV ciklas: vienas eksperimentas = požymių rinkinys + modelis (+ parametrai).
Visi eksperimentai naudoja tuos pačius fold'us (base.parquet: fold, is_test).

    python models/train.py --list                     # eksperimentų sąrašas
    python models/train.py --exp lgb_full cat_full    # 5-fold CV
    python models/train.py --final --exp lgb_full     # apmokyti ant viso train ir prognozuoti test

Rezultatai: reports/results.csv, OOF / test prognozės: data/processed/preds/
Tikslas y = log(price). Nuo fold'o priklausantys požymiai (target encoding, KNN comps,
TF-IDF teksto modelis, PCA) skaičiuojami tik iš train dalies; train eilutėms — vidiniais fold'ais.
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, REPORTS, TRAINED, SEED, N_FOLDS, N_JOBS, USE_GPU

PREDS = PROC / "preds"
PREDS.mkdir(exist_ok=True)
BUDGET = float(os.environ.get("BUDGET", 1e9))   # sek.; virš jo nauji fold'ai nepradedami
CAT_BASE = ["type", "title_kind", "loc1", "location"]
NUM_BASE = ["bedrooms", "bathrooms", "indoor", "outdoor", "log_indoor", "log_outdoor",
            "bath_per_bed", "indoor_per_bed", "out_to_in", "n_features", "no_bedroom_title",
            "is_land", "area_built", "area_plot", "log_area_built", "log_area_plot", "log_area_main", "plot_to_built"]
GEO_COLS = ["geo_lat", "geo_lon", "dist_marbella", "dist_malaga", "dist_coast", "is_subarea"]
N_SVD = 32


# ---------------------------------------------------------------- duomenys
def _text_matrix(df: pd.DataFrame):
    """TF-IDF (1–2 gramos) aprašymams. Žodynas ir SVD mokomi tik ant ne-test eilučių (tikslas nenaudojamas)."""
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    cache = PROC / "text_tfidf.joblib"
    if cache.exists():
        c = joblib.load(cache)
        if c["n"] == len(df) and (c["refs"] == df["reference"].values).all():
            return c["X"], c["svd"]
    docs = df["description"].fillna("").values
    fit_mask = ~df["is_test"].values
    vec = TfidfVectorizer(min_df=5, max_df=0.6, ngram_range=(1, 2), max_features=60000,
                          sublinear_tf=True, strip_accents="unicode")
    vec.fit(docs[fit_mask])
    X = vec.transform(docs).tocsr().astype(np.float32)
    svd = TruncatedSVD(N_SVD, random_state=SEED).fit(X[fit_mask])
    S = svd.transform(X).astype(np.float32)
    joblib.dump({"n": len(df), "refs": df["reference"].values, "X": X, "svd": S}, cache)
    return X, S


def load_all():
    df = pd.read_parquet(PROC / "base.parquet")
    for name in ("colors.parquet", "clip_scores.parquet"):
        p = PROC / name
        if p.exists():
            df = df.merge(pd.read_parquet(p), on="reference", how="left")
    emb = None
    if (PROC / "clip_mean_emb.npy").exists():
        E = np.load(PROC / "clip_mean_emb.npy")
        refs = pd.read_csv(PROC / "clip_mean_emb_refs.csv")["reference"].map(str)
        pos = pd.Series(np.arange(len(refs)), index=refs.values)
        emb = np.full((len(df), E.shape[1]), np.nan, np.float32)
        ix = df["reference"].map(pos)
        ok = ix.notna().values
        emb[ok] = E[ix[ok].astype(int).values]
    txt = None
    if "description" in df and df["description"].str.len().gt(0).any():
        txt, S = _text_matrix(df)
        df = pd.concat([df, pd.DataFrame(S, columns=[f"svd_{i}" for i in range(N_SVD)], index=df.index)], axis=1)
    return df, emb, txt


# ---------------------------------------------------------------- metrikos
def metrics(y_log: np.ndarray, p_log: np.ndarray) -> dict:
    y, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(p - y) / y
    ss = lambda a, b: 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()
    return dict(MAPE=100 * ape.mean(), MdAPE=100 * np.median(ape), MAE=np.abs(p - y).mean(),
                RMSE_log=np.sqrt(((p_log - y_log) ** 2).mean()), R2_log=ss(y_log, p_log), R2=ss(y, p))


# ---------------------------------------------------------------- savas KNN
def knn_search(Xq: np.ndarray, Xb: np.ndarray, k: int, chunk: int = 2048):
    """Brute-force euklidinis KNN (iš kursinio). Grąžina (idx, dist) (nq, k)."""
    bb = (Xb * Xb).sum(1)
    I = np.empty((len(Xq), k), np.int64)
    D = np.empty((len(Xq), k), np.float32)
    for s in range(0, len(Xq), chunk):
        q = Xq[s:s + chunk]
        d2 = np.maximum((q * q).sum(1)[:, None] + bb[None] - 2 * q @ Xb.T, 0)
        part = np.argpartition(d2, k - 1, axis=1)[:, :k]
        pd_ = np.take_along_axis(d2, part, 1)
        o = np.argsort(pd_, 1)
        I[s:s + chunk] = np.take_along_axis(part, o, 1)
        D[s:s + chunk] = np.sqrt(np.take_along_axis(pd_, o, 1))
    return I, D


# ---------------------------------------------------------------- nuo fold'o priklausantys požymiai
class FoldFeatures:
    """fit ant train eilučių, transform bet kurioms. Train eilutėms naudojamas inner-OOF."""

    def __init__(self, opts: set, emb: np.ndarray | None, txt=None):
        self.opts, self.emb, self.txt = opts, emb, txt

    @staticmethod
    def _te(tr: pd.DataFrame, ap: pd.DataFrame, col: str, target: str, m: float = 20):
        """Target encoding su glodinimu."""
        g = tr.groupby(col)[target].agg(["mean", "count"])
        glob = tr[target].mean()
        enc = (g["mean"] * g["count"] + glob * m) / (g["count"] + m)
        return ap[col].map(enc).fillna(glob).values, ap[col].map(g["count"]).fillna(0).values

    def _knn_space(self, d: pd.DataFrame, stats) -> np.ndarray:
        cols = ["log_indoor", "log_outdoor", "bedrooms", "bathrooms"]
        X = d[cols].fillna(stats["med"]).values.astype(np.float32)
        X = (X - stats["mu"]) / stats["sd"]
        X = np.hstack([X, 2.0 * d[["te_loc1", "te_loc2"]].values.astype(np.float32) / stats["te_sd"],
                       pd.get_dummies(d["type"]).reindex(columns=stats["types"], fill_value=0).values * 1.0])
        return X.astype(np.float32)

    def _block(self, tr: pd.DataFrame, ap: pd.DataFrame) -> pd.DataFrame:
        """Požymiai eilutėms `ap`, apskaičiuoti tik iš `tr`."""
        out = pd.DataFrame(index=ap.index)
        area = "area_main" if "area_main" in tr else "indoor"     # sklypams — sklypo plotas
        tr = tr.assign(ppm2=tr["y"] - np.log(tr[area]))
        cols = ["location", "loc1", "loc2"] + (["municipality"] if "geo" in self.opts and "municipality" in tr else [])
        for c in cols:
            out[f"te_{c}"], out[f"cnt_{c}"] = self._te(tr, ap, c, "y")
            tr2 = tr[tr["ppm2"].notna()]
            out[f"ppm2_{c}"], _ = self._te(tr2, ap, c, "ppm2")
        out["te_type_loc2"], _ = self._te(tr.assign(tl=tr["type"] + tr["loc2"]),
                                          ap.assign(tl=ap["type"] + ap["loc2"]), "tl", "y")
        out["est_from_ppm2"] = out["ppm2_location"] + np.log(ap[area])
        if "geo" in self.opts and "municipality" in tr:         # objekto rūšis × savivaldybė
            k = lambda d: d["title_kind"] + "|" + d["municipality"]
            out["te_kind_muni"], _ = self._te(tr.assign(km=k(tr)), ap.assign(km=k(ap)), "km", "y", m=10)
            out["ppm2_kind_muni"], _ = self._te(tr[tr["ppm2"].notna()].assign(km=k(tr[tr["ppm2"].notna()])),
                                                ap.assign(km=k(ap)), "km", "ppm2", m=10)
        g = tr.groupby("location")["y"]                          # vietovės kainų sklaida
        out["loc_y_std"] = ap["location"].map(g.std()).values
        out["loc_y_q25"] = ap["location"].map(g.quantile(0.25)).values
        out["loc_y_q75"] = ap["location"].map(g.quantile(0.75)).values
        if "tfidf" in self.opts and self.txt is not None:
            from sklearn.linear_model import Ridge
            r = Ridge(alpha=3.0).fit(self.txt[tr.index.values], tr["y"].values - tr["y"].mean())
            out["tfidf_ridge"] = r.predict(self.txt[ap.index.values]) + tr["y"].mean()
        if "knn" in self.opts:
            ap2 = ap.join(out[["te_loc1", "te_loc2"]])
            trte = tr.copy()
            trte["te_loc1"], _ = self._te(tr, tr, "loc1", "y")
            trte["te_loc2"], _ = self._te(tr, tr, "loc2", "y")
            kc = ["log_indoor", "log_outdoor", "bedrooms", "bathrooms"]
            med = tr[kc].median().values
            st = dict(med=dict(zip(kc, med)), mu=tr[kc].fillna(tr[kc].median()).mean().values,
                      sd=tr[kc].fillna(tr[kc].median()).std().values + 1e-6,
                      te_sd=trte[["te_loc1", "te_loc2"]].std().values + 1e-6,
                      types=sorted(tr["type"].unique()))
            Xb, Xq = self._knn_space(trte, st), self._knn_space(ap2, st)
            if self.emb is not None and "knn_img" in self.opts:
                Eb, Eq = np.nan_to_num(self.emb[tr.index]), np.nan_to_num(self.emb[ap.index])
                Xb, Xq = np.hstack([Xb, 1.5 * Eb]), np.hstack([Xq, 1.5 * Eq])
            I, D = knn_search(Xq, Xb, 10)
            yb = tr["y"].values
            w = 1 / (D + 1e-3)
            out["knn_mean"] = (yb[I] * w).sum(1) / w.sum(1)
            out["knn_median"] = np.median(yb[I], 1)
            out["knn_std"] = yb[I].std(1)
            out["knn_dist"] = D.mean(1)
        return out

    def fit_transform(self, tr: pd.DataFrame, va: pd.DataFrame):
        inner = (tr["dup_group"].values * 7919) % N_FOLDS       # vidiniai fold'ai train eilutėms
        parts = [self._block(tr[inner != k], tr[inner == k]) for k in range(N_FOLDS)]
        return pd.concat(parts).loc[tr.index], self._block(tr, va)


def emb_pca(emb, tr_idx, va_idx, n=24):
    from sklearn.decomposition import PCA
    Etr, Eva = emb[tr_idx], emb[va_idx]
    ok = ~np.isnan(Etr).any(1)
    p = PCA(n, random_state=SEED).fit(Etr[ok])
    f = lambda E: np.where(np.isnan(E).any(1)[:, None], np.nan, p.transform(np.nan_to_num(E)))
    cols = [f"emb_pc{i}" for i in range(n)]
    return pd.DataFrame(f(Etr), columns=cols), pd.DataFrame(f(Eva), columns=cols)


# ---------------------------------------------------------------- požymių rinkiniai
def static_cols(df: pd.DataFrame, opts: set) -> list[str]:
    cols = [c for c in NUM_BASE if c in df]
    if "feat" in opts:
        cols += [c for c in df if c.startswith("f_")]
    if "text" in opts:
        cols += [c for c in df if c.startswith("txt_")] + (["desc_len"] if "desc_len" in df else [])
    if "tfidf" in opts:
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


# ---------------------------------------------------------------- modeliai
LGB_DEFAULT = dict(n_estimators=4000, learning_rate=0.02, num_leaves=63, min_child_samples=15, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, cat_smooth=20, min_data_per_group=30)
CAT_DEFAULT = dict(iterations=3000, learning_rate=0.04, depth=7, l2_leaf_reg=3, loss_function="RMSE")


def _cat_prepare(Xtr, Xva, cat_cols, kind):
    Xtr, Xva = Xtr.copy(), Xva.copy()
    for c in cat_cols:
        if kind == "lgb":
            cats = pd.Categorical(Xtr[c]).categories
            Xtr[c] = pd.Categorical(Xtr[c], categories=cats)
            Xva[c] = pd.Categorical(Xva[c], categories=cats)
        else:
            Xtr[c], Xva[c] = Xtr[c].map(str), Xva[c].map(str)
    return Xtr, Xva


def fit_gbdt(model, Xtr, ytr, Xes, yes, cat_cols, params, seed):
    """Boosting modelis su early stopping pagal atskirą vidinį pjūvį (ne pagal validacijos fold'ą)."""
    if model == "lgb":
        import lightgbm as lgb
        Xtr, Xes = _cat_prepare(Xtr, Xes, cat_cols, "lgb")
        m = lgb.LGBMRegressor(**{**LGB_DEFAULT, **params}, random_state=seed, verbose=-1, n_jobs=N_JOBS)
        m.fit(Xtr, ytr, eval_set=[(Xes, yes)], callbacks=[lgb.early_stopping(200, verbose=False)])
        return m
    if model == "cat":
        from catboost import CatBoostRegressor
        Xtr, Xes = _cat_prepare(Xtr, Xes, cat_cols, "cat")
        m = CatBoostRegressor(**{**CAT_DEFAULT, **params}, random_seed=seed, verbose=0, thread_count=N_JOBS,
                              od_type="Iter", od_wait=200, allow_writing_files=False,
                              **({"task_type": "GPU"} if USE_GPU else {}))
        m.fit(Xtr, ytr, cat_features=cat_cols, eval_set=(Xes, yes))
        return m
    if model == "xgb":
        import xgboost as xgb
        m = xgb.XGBRegressor(**{**dict(n_estimators=4000, learning_rate=0.02, max_depth=7, subsample=0.8,
                                       colsample_bytree=0.5, min_child_weight=3, reg_lambda=1.0), **params},
                             random_state=seed, n_jobs=N_JOBS, early_stopping_rounds=200,
                             device="cuda" if USE_GPU else "cpu")
        m.fit(Xtr.drop(columns=cat_cols), ytr, eval_set=[(Xes.drop(columns=cat_cols), yes)], verbose=False)
        return m
    raise ValueError(model)


def predict_gbdt(m, model, Xva, cat_cols, Xtr_ref):
    if model == "lgb":
        _, Xva = _cat_prepare(Xtr_ref, Xva, cat_cols, "lgb")
    elif model == "cat":
        _, Xva = _cat_prepare(Xtr_ref, Xva, cat_cols, "cat")
    elif model == "xgb":
        Xva = Xva.drop(columns=cat_cols)
    return m.predict(Xva)


def fit_sklearn(model, Xtr, ytr, cat_cols):
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    Xtr = Xtr.drop(columns=cat_cols).replace([np.inf, -np.inf], np.nan)
    clip = None
    if model in ("ridge", "mlp"):                     # tiesiniams / NN — apkarpyti išskirtis
        clip = (Xtr.quantile(0.005), Xtr.quantile(0.995))
        Xtr = Xtr.clip(*clip, axis=1)
    if model == "ridge":
        from sklearn.linear_model import RidgeCV
        est = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                            RidgeCV(alphas=np.logspace(-2, 3, 20)))
    elif model == "rf":
        from sklearn.ensemble import RandomForestRegressor
        est = make_pipeline(SimpleImputer(strategy="median"),
                            RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.4,
                                                  n_jobs=N_JOBS, random_state=SEED))
    elif model == "mlp":
        from sklearn.neural_network import MLPRegressor
        est = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                            MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-2, learning_rate_init=1e-3,
                                         batch_size=128, early_stopping=True, max_iter=300, random_state=SEED))
    else:
        raise ValueError(model)
    est.fit(Xtr, ytr)
    return {"est": est, "clip": clip, "cat_cols": cat_cols}


def predict_sklearn(m, Xva):
    Xva = Xva.drop(columns=m["cat_cols"]).replace([np.inf, -np.inf], np.nan)
    if m["clip"] is not None:
        Xva = Xva.clip(*m["clip"], axis=1)
    return m["est"].predict(Xva)


# ---------------------------------------------------------------- eksperimentai
IMG = {"colors", "clip", "emb", "knn_img"}
TAB = {"cat", "feat", "loc", "text"}
ALL = TAB | {"tfidf", "geo", "knn"} | IMG
SEL = TAB | {"tfidf", "geo", "clip", "emb"}
EXPS = {
    # pavadinimas: (modelis, požymių opcijos, parametrai)
    "naive_ppm2":  ("naive", {"loc"}, {}),
    "ridge_tab":   ("ridge", {"feat", "loc"}, {}),
    "rf_tab":      ("rf", {"feat", "loc"}, {}),
    "knn_reg":     ("knnreg", {"loc", "knn", "knn_img"}, {}),
    # --- ablacija (LightGBM): kiekvienas žingsnis prideda po grupę
    "lgb_basic":   ("lgb", {"cat"}, {}),
    "lgb_feat":    ("lgb", {"cat", "feat"}, {}),
    "lgb_loc":     ("lgb", {"cat", "feat", "loc"}, {}),
    "lgb_text":    ("lgb", TAB, {}),
    "lgb_tfidf":   ("lgb", TAB | {"tfidf"}, {}),
    "lgb_geo":     ("lgb", TAB | {"tfidf", "geo"}, {}),
    "lgb_knn":     ("lgb", TAB | {"tfidf", "geo", "knn"}, {}),
    "lgb_colors":  ("lgb", TAB | {"tfidf", "geo", "knn", "colors"}, {}),
    "lgb_clip":    ("lgb", TAB | {"tfidf", "geo", "knn", "colors", "clip"}, {}),
    "lgb_full":    ("lgb", ALL, {}),
    "lgb_clean":   ("lgb", ALL | {"clean"}, {}),
    "lgb_sel":     ("lgb", SEL | {"clean"}, {}),          # be KNN ir spalvų (ablacijoje jie nepadėjo)
    "lgb_tuned":   ("lgb", ALL | {"clean", "tuned"}, {}),
    "lgb_q":       ("lgb", ALL | {"clean", "tuned"}, {"objective": "quantile", "alpha": 0.45}),
    "lgb_seeds":   ("lgb", SEL | {"clean"}, {"seeds": [42, 7, 2024]}),
    "lgb_sel_q":   ("lgb", SEL | {"clean"}, {"objective": "quantile", "alpha": 0.45}),
    # --- kiti modeliai su visais požymiais
    "cat_full":    ("cat", ALL | {"clean"}, {}),
    "cat_sel":     ("cat", SEL | {"clean"}, {}),
    "cat_q":       ("cat", SEL | {"clean"}, {"loss_function": "Quantile:alpha=0.45"}),
    "xgb_full":    ("xgb", ALL | {"clean"}, {}),
    "mlp_full":    ("mlp", (ALL - {"cat"}) | {"clean"}, {}),
    "rf_full":     ("rf", (ALL - {"cat"}) | {"clean"}, {}),
}


def exp_params(exp):
    model, opts, params = EXPS[exp]
    params = dict(params)
    if "tuned" in opts:
        p = REPORTS / f"best_params_{model}.json"
        if p.exists():
            params = {**json.loads(p.read_text()), **params}
        else:
            print(f"[{exp}] {p.name} nerasta — naudojami numatytieji parametrai (paleiskite models/tune.py)")
    seeds = params.pop("seeds", [SEED])
    return model, opts, params, seeds


def build(df, emb, txt, tr_idx, va_idx, opts):
    tr, va = df.loc[tr_idx], df.loc[va_idx]
    cols = static_cols(df, opts)
    cc = cat_cols_for(df, opts)
    Xtr = tr[cols + cc].reset_index(drop=True)
    Xva = va[cols + cc].reset_index(drop=True)
    if opts & {"loc", "knn", "tfidf"}:
        ftr, fva = FoldFeatures(opts, emb, txt).fit_transform(tr, va)
        keep = [c for c in ftr if (c.startswith("knn") and "knn" in opts)
                or (c == "tfidf_ridge" and "tfidf" in opts)
                or (not c.startswith(("knn", "tfidf")) and "loc" in opts)]
        Xtr = pd.concat([Xtr, ftr[keep].reset_index(drop=True)], axis=1)
        Xva = pd.concat([Xva, fva[keep].reset_index(drop=True)], axis=1)
    if "emb" in opts and emb is not None:
        etr, eva = emb_pca(emb, np.asarray(tr_idx), np.asarray(va_idx))
        Xtr, Xva = pd.concat([Xtr, etr], axis=1), pd.concat([Xva, eva], axis=1)
    return Xtr, Xva, cc


def fit_and_predict(model, df, emb, txt, tr_idx, va_idx, opts, params, seeds, save_as=None):
    """Apmoko modelį ant tr_idx ir grąžina prognozes va_idx eilutėms."""
    if "clean" in opts:
        tr_idx = tr_idx[df.loc[tr_idx, "noise"].values == 0]
    if model in ("naive", "knnreg"):
        _, fva = FoldFeatures(opts, emb, txt).fit_transform(df.loc[tr_idx], df.loc[va_idx])
        if model == "knnreg":
            return fva["knn_mean"].values
        est = fva["est_from_ppm2"].where(df.loc[va_idx, "no_bedroom_title"].values == 0)
        return est.fillna(fva["te_location"]).values
    Xtr, Xva, cc = build(df, emb, txt, tr_idx, va_idx, opts)
    ytr = df.loc[tr_idx, "y"].values
    if model in ("lgb", "cat", "xgb"):
        preds, models = [], []
        for s in seeds:
            es = np.random.default_rng(s).random(len(Xtr)) < 0.1
            m = fit_gbdt(model, Xtr[~es].reset_index(drop=True), ytr[~es], Xtr[es].reset_index(drop=True),
                         ytr[es], cc, params, s)
            preds.append(predict_gbdt(m, model, Xva, cc, Xtr))
            models.append(m)
        p = np.mean(preds, 0)
    else:
        m = fit_sklearn(model, Xtr, ytr, cc)
        p, models = predict_sklearn(m, Xva), [m]
    if save_as:
        import joblib
        joblib.dump({"models": models, "kind": model, "columns": list(Xtr.columns), "cat_cols": cc,
                     "opts": sorted(opts)}, TRAINED / f"{save_as}.joblib")
    return p


def run(exp: str, data=None):
    model, opts, params, seeds = exp_params(exp)
    df, emb, txt = data or load_all()
    if (opts & IMG) and (emb is None or not any(c.startswith("clip_") for c in df)):
        print(f"[{exp}] trūksta nuotraukų požymių — praleidžiama")
        return
    t0 = time.time()
    trv = df[~df["is_test"]]
    oof = np.full(len(df), np.nan)
    for k in range(N_FOLDS):
        tr_idx = trv.index[trv["fold"] != k]
        va_idx = trv.index[trv["fold"] == k]
        fold_file = PREDS / f"{exp}__fold{k}.npy"
        if fold_file.exists():                      # pratęsimas po nutrūkimo
            oof[va_idx] = np.load(fold_file)
            continue
        if time.time() - t0 > BUDGET:
            print(f"[{exp}] laiko biudžetas baigėsi po fold {k - 1}; paleiskite dar kartą")
            return
        p = fit_and_predict(model, df, emb, txt, tr_idx, va_idx, opts, params, seeds)
        oof[va_idx] = p
        np.save(fold_file, p)
        print(f"  [{exp}] fold {k}: MAPE {metrics(df.loc[va_idx, 'y'].values, p)['MAPE']:.2f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    mask = ~df["is_test"].values
    res = {"exp": exp, "model": model, "opts": "+".join(sorted(opts)),
           "params": json.dumps({**params, **({"seeds": seeds} if len(seeds) > 1 else {})}),
           **metrics(df["y"].values[mask], oof[mask]), "sec": round(time.time() - t0)}
    np.savez(PREDS / f"{exp}.npz", oof=oof)
    out = REPORTS / "results.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    if len(old):
        old = old[old["exp"] != exp]
    pd.concat([old, pd.DataFrame([res])]).to_csv(out, index=False)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)


def run_final(exp: str, data=None):
    """Apmoko ant VISŲ ne-test eilučių, prognozuoja atidėtą test rinkinį, išsaugo modelį."""
    model, opts, params, seeds = exp_params(exp)
    df, emb, txt = data or load_all()
    t0 = time.time()
    tr_idx = df.index[~df["is_test"]]
    te_idx = df.index[df["is_test"]]
    p = fit_and_predict(model, df, emb, txt, tr_idx, te_idx, opts, params, seeds,
                        save_as=None if model in ("naive", "knnreg") else exp)
    np.save(PREDS / f"{exp}__test.npy", p)
    r = metrics(df.loc[te_idx, "y"].values, p)
    print(f"[{exp}] TEST  MAPE {r['MAPE']:.2f}  MdAPE {r['MdAPE']:.2f}  R2log {r['R2_log']:.3f}  "
          f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--final", action="store_true", help="apmokyti ant viso train ir prognozuoti test")
    a = ap.parse_args()
    if a.list or not a.exp:
        print("\n".join(f"{k:12s} {v[0]:7s} {'+'.join(sorted(v[1]))} {v[2] or ''}" for k, v in EXPS.items()))
    else:
        data = load_all()
        for e in a.exp:
            run_final(e, data) if a.final else run(e, data)

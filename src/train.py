"""
Bendras CV ciklas: vienas eksperimentas = požymių rinkinys + modelis.
Visi eksperimentai naudoja tuos pačius fold'us (base.parquet: fold, is_test).

    python src/train.py --exp cat_full            # vienas eksperimentas
    python src/train.py --list                    # eksperimentų sąrašas

Rezultatai: reports/results.csv, OOF / test prognozės: data/processed/preds/<exp>.npz
Tikslas y = log(price). Nuo fold'o priklausantys požymiai (target encoding, KNN comps,
PCA, TF-IDF) skaičiuojami tik iš train dalies; train eilutėms — vidiniais fold'ais.
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, REPORTS, SEED, N_FOLDS, N_JOBS, USE_GPU

PREDS = PROC / "preds"
PREDS.mkdir(exist_ok=True)
BUDGET = float(os.environ.get("BUDGET", 1e9))   # sek.; virš jo nauji fold'ai nepradedami
CAT_COLS = ["type", "title_kind", "loc1", "location"]
NUM_BASE = ["bedrooms", "bathrooms", "indoor", "outdoor", "log_indoor", "log_outdoor",
            "bath_per_bed", "indoor_per_bed", "out_to_in", "n_features", "no_bedroom_title"]


# ---------------------------------------------------------------- duomenys
def load_all() -> tuple[pd.DataFrame, np.ndarray | None]:
    df = pd.read_parquet(PROC / "base.parquet")
    for name in ("colors.parquet", "clip_scores.parquet"):
        p = PROC / name
        if p.exists():
            df = df.merge(pd.read_parquet(p), on="reference", how="left")
    emb = None
    if (PROC / "clip_mean_emb.npy").exists():
        E = np.load(PROC / "clip_mean_emb.npy")
        refs = pd.read_csv(PROC / "clip_mean_emb_refs.csv")["reference"].astype(str)
        pos = pd.Series(np.arange(len(refs)), index=refs.values)
        emb = np.full((len(df), E.shape[1]), np.nan, np.float32)
        ix = df["reference"].map(pos)
        ok = ix.notna().values
        emb[ok] = E[ix[ok].astype(int).values]
    return df, emb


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

    def __init__(self, opts: set, emb: np.ndarray | None):
        self.opts, self.emb = opts, emb

    # target encoding su glodinimu
    @staticmethod
    def _te(tr: pd.DataFrame, ap: pd.DataFrame, col: str, target: str, m: float = 20):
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
        tr = tr.assign(ppm2=tr["y"] - np.log(tr["indoor"]))
        for c in ("location", "loc1", "loc2"):
            out[f"te_{c}"], out[f"cnt_{c}"] = self._te(tr, ap, c, "y")
            tr2 = tr[tr["ppm2"].notna()]
            out[f"ppm2_{c}"], _ = self._te(tr2, ap, c, "ppm2")
        out["te_type_loc2"], _ = self._te(tr.assign(tl=tr["type"] + tr["loc2"]),
                                          ap.assign(tl=ap["type"] + ap["loc2"]), "tl", "y")
        out["est_from_ppm2"] = out["ppm2_location"] + np.log(ap["indoor"])
        if "knn" in self.opts:
            ap2 = ap.join(out[["te_loc1", "te_loc2"]])
            trte = tr.copy()
            trte["te_loc1"], _ = self._te(tr, tr, "loc1", "y")
            trte["te_loc2"], _ = self._te(tr, tr, "loc2", "y")
            cols = ["log_indoor", "log_outdoor", "bedrooms", "bathrooms"]
            med = tr[cols].median().values
            st = dict(med=dict(zip(cols, med)), mu=tr[cols].fillna(tr[cols].median()).mean().values,
                      sd=tr[cols].fillna(tr[cols].median()).std().values + 1e-6,
                      te_sd=trte[["te_loc1", "te_loc2"]].std().values + 1e-6,
                      types=sorted(tr["type"].unique()))
            Xb, Xq = self._knn_space(trte, st), self._knn_space(ap2, st)
            if self.emb is not None and "knn_img" in self.opts:
                Eb, Eq = self.emb[tr.index], self.emb[ap.index]
                Eb, Eq = np.nan_to_num(Eb), np.nan_to_num(Eq)
                Xb, Xq = np.hstack([Xb, 1.5 * Eb]), np.hstack([Xq, 1.5 * Eq])
            K = 10
            I, D = knn_search(Xq, Xb, K)
            yb = tr["y"].values
            w = 1 / (D + 1e-3)
            out["knn_mean"] = (yb[I] * w).sum(1) / w.sum(1)
            out["knn_median"] = np.median(yb[I], 1)
            out["knn_std"] = yb[I].std(1)
            out["knn_dist"] = D.mean(1)
        return out

    def fit_transform(self, tr: pd.DataFrame, va: pd.DataFrame):
        # train eilutės: vidiniai fold'ai (be savo pačių tikslo)
        inner = (tr["dup_group"].values * 7919) % N_FOLDS
        parts = []
        for k in range(N_FOLDS):
            m = inner == k
            parts.append(self._block(tr[~m], tr[m]))
        f_tr = pd.concat(parts).loc[tr.index]
        f_va = self._block(tr, va)
        return f_tr, f_va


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
    if "colors" in opts:
        cols += [c for c in df if c.startswith("col_")]
    if "clip" in opts:
        cols += [c for c in df if c.startswith("clip_")] + (["n_images"] if "n_images" in df else [])
    return cols


# ---------------------------------------------------------------- modeliai
def fit_predict(model: str, Xtr, ytr, Xva, cat_cols, Xva_es=None, yva_es=None):
    if model == "lgb":
        import lightgbm as lgb
        Xtr, Xva = Xtr.copy(), Xva.copy()
        for c in cat_cols:
            cats = pd.Categorical(Xtr[c]).categories
            Xtr[c] = pd.Categorical(Xtr[c], categories=cats)
            Xva[c] = pd.Categorical(Xva[c], categories=cats)
        m = lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.02, num_leaves=63, min_child_samples=15,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                              cat_smooth=20, min_data_per_group=30, random_state=SEED, verbose=-1, n_jobs=N_JOBS)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva_es)] if yva_es is not None else None,
              callbacks=[lgb.early_stopping(200, verbose=False)] if yva_es is not None else None)
        return m.predict(Xva), m
    if model == "cat":
        from catboost import CatBoostRegressor
        Xtr, Xva = Xtr.copy(), Xva.copy()
        for c in cat_cols:
            Xtr[c], Xva[c] = Xtr[c].astype(str), Xva[c].astype(str)
        m = CatBoostRegressor(iterations=2500, learning_rate=0.04, depth=7, l2_leaf_reg=3, loss_function="RMSE",
                              random_seed=SEED, verbose=0, thread_count=N_JOBS, od_type="Iter", od_wait=200,
                              **({"task_type": "GPU"} if USE_GPU else {}))
        m.fit(Xtr, ytr, cat_features=cat_cols, eval_set=(Xva, yva_es) if yva_es is not None else None)
        return m.predict(Xva), m
    if model == "xgb":
        import xgboost as xgb
        Xtr, Xva = Xtr.drop(columns=cat_cols), Xva.drop(columns=cat_cols)
        m = xgb.XGBRegressor(n_estimators=3000, learning_rate=0.02, max_depth=7, subsample=0.8, colsample_bytree=0.5,
                             min_child_weight=3, reg_lambda=1.0, random_state=SEED, n_jobs=N_JOBS,
                             device="cuda" if USE_GPU else "cpu",
                             early_stopping_rounds=200 if yva_es is not None else None)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva_es)] if yva_es is not None else None, verbose=False)
        return m.predict(Xva), m
    # sklearn modeliai (be kategorijų — vietą atstoja target encoding)
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    Xtr, Xva = Xtr.drop(columns=cat_cols), Xva.drop(columns=cat_cols)
    Xtr = Xtr.replace([np.inf, -np.inf], np.nan)
    Xva = Xva.replace([np.inf, -np.inf], np.nan)
    if model in ("ridge", "mlp"):                     # tiesiniams / NN — apkarpyti išskirtis
        lo, hi = Xtr.quantile(0.005), Xtr.quantile(0.995)
        Xtr, Xva = Xtr.clip(lo, hi, axis=1), Xva.clip(lo, hi, axis=1)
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
    return est.predict(Xva), est


# ---------------------------------------------------------------- eksperimentai
EXPS = {
    # pavadinimas: (modelis, požymių opcijos)
    "naive_ppm2":     ("naive", {"loc"}),
    "ridge_tab":      ("ridge", {"feat", "loc"}),
    "rf_tab":         ("rf", {"feat", "loc"}),
    "lgb_basic":      ("lgb", {"cat"}),                       # tik bazė + kategorinė vieta
    "lgb_feat":       ("lgb", {"cat", "feat"}),
    "lgb_loc":        ("lgb", {"cat", "feat", "loc"}),
    "lgb_text":       ("lgb", {"cat", "feat", "loc", "text"}),
    "lgb_knn":        ("lgb", {"cat", "feat", "loc", "text", "knn"}),
    "lgb_colors":     ("lgb", {"cat", "feat", "loc", "text", "knn", "colors"}),
    "lgb_clip":       ("lgb", {"cat", "feat", "loc", "text", "knn", "colors", "clip"}),
    "lgb_full":       ("lgb", {"cat", "feat", "loc", "text", "knn", "colors", "clip", "emb", "knn_img"}),
    "cat_full":       ("cat", {"cat", "feat", "loc", "text", "knn", "colors", "clip", "emb", "knn_img"}),
    "xgb_full":       ("xgb", {"cat", "feat", "loc", "text", "knn", "colors", "clip", "emb", "knn_img"}),
    "mlp_full":       ("mlp", {"feat", "loc", "text", "knn", "colors", "clip", "emb", "knn_img"}),
    "rf_full":        ("rf", {"feat", "loc", "text", "knn", "colors", "clip", "emb", "knn_img"}),
    "knn_reg":        ("knnreg", {"loc", "knn", "knn_img"}),
    "cat_notimg":     ("cat", {"cat", "feat", "loc", "text", "knn"}),
}


def build(df, emb, tr_idx, va_idx, opts):
    tr, va = df.loc[tr_idx], df.loc[va_idx]
    cols = static_cols(df, opts)
    Xtr, Xva = tr[cols].reset_index(drop=True), va[cols].reset_index(drop=True)
    cat_cols = []
    if "cat" in opts:
        cat_cols = CAT_COLS
        Xtr = pd.concat([Xtr, tr[CAT_COLS].reset_index(drop=True)], axis=1)
        Xva = pd.concat([Xva, va[CAT_COLS].reset_index(drop=True)], axis=1)
    if opts & {"loc", "knn"}:
        ff = FoldFeatures(opts, emb)
        ftr, fva = ff.fit_transform(tr, va)
        keep = [c for c in ftr if (c.startswith("knn") and "knn" in opts) or (not c.startswith("knn") and "loc" in opts)]
        Xtr = pd.concat([Xtr, ftr[keep].reset_index(drop=True)], axis=1)
        Xva = pd.concat([Xva, fva[keep].reset_index(drop=True)], axis=1)
    if "emb" in opts and emb is not None:
        etr, eva = emb_pca(emb, np.asarray(tr_idx), np.asarray(va_idx))
        Xtr, Xva = pd.concat([Xtr, etr], axis=1), pd.concat([Xva, eva], axis=1)
    return Xtr, Xva, cat_cols


def run(exp: str):
    model, opts = EXPS[exp]
    df, emb = load_all()
    if ("colors" in opts and not any(c.startswith("col_") for c in df)) or \
       (opts & {"clip", "emb", "knn_img"} and emb is None):
        print(f"[{exp}] trūksta vaizdo požymių — praleidžiama")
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
        if model == "naive":
            _, fva = FoldFeatures(opts, emb).fit_transform(df.loc[tr_idx], df.loc[va_idx])
            est = fva["est_from_ppm2"].where(df.loc[va_idx, "no_bedroom_title"].values == 0)
            p = est.fillna(fva["te_location"]).values
        elif model == "knnreg":
            _, fva = FoldFeatures(opts, emb).fit_transform(df.loc[tr_idx], df.loc[va_idx])
            p = fva["knn_mean"].values
        else:
            Xtr, Xva, cc = build(df, emb, tr_idx, va_idx, opts)
            # early stopping: atskiras 10 % vidinis validavimo pjūvis iš train (ne iš val fold'o!)
            ytr = df.loc[tr_idx, "y"].values
            if model in ("lgb", "cat", "xgb"):
                rng = np.random.default_rng(SEED + k)
                es = rng.random(len(Xtr)) < 0.1
                _, m = fit_predict(model, Xtr[~es].reset_index(drop=True), ytr[~es],
                                   Xtr[es].reset_index(drop=True), cc, yva_es=ytr[es])
                p = predict_with(m, model, Xva, cc, Xtr)
            else:
                p, _ = fit_predict(model, Xtr, ytr, Xva, cc)
        oof[va_idx] = p
        np.save(fold_file, p)
        print(f"  fold {k}: MAPE {metrics(df.loc[va_idx, 'y'].values, p)['MAPE']:.2f}  ({time.time() - t0:.0f}s)")
    mask = ~df["is_test"].values
    res = metrics(df["y"].values[mask], oof[mask])
    res = {"exp": exp, "model": model, "opts": "+".join(sorted(opts)), "n_feat": None, **res,
           "sec": round(time.time() - t0)}
    np.savez(PREDS / f"{exp}.npz", oof=oof)
    out = REPORTS / "results.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    old = old[old.get("exp", pd.Series(dtype=str)) != exp] if len(old) else old
    pd.concat([old, pd.DataFrame([res])]).to_csv(out, index=False)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}))


def predict_with(m, model, Xva, cc, Xtr_ref):
    Xva = Xva.copy()
    if model == "lgb":
        for c in cc:
            Xva[c] = pd.Categorical(Xva[c], categories=pd.Categorical(Xtr_ref[c]).categories)
        return m.predict(Xva)
    if model == "cat":
        for c in cc:
            Xva[c] = Xva[c].astype(str)
        return m.predict(Xva)
    if model == "xgb":
        return m.predict(Xva.drop(columns=cc))
    return m.predict(Xva)


def run_final(exp: str):
    """Apmoko ant VISŲ ne-test eilučių ir prognozuoja atidėtą test rinkinį."""
    model, opts = EXPS[exp]
    df, emb = load_all()
    t0 = time.time()
    tr_idx = df.index[~df["is_test"]]
    te_idx = df.index[df["is_test"]]
    if model in ("naive", "knnreg"):
        _, fte = FoldFeatures(opts, emb).fit_transform(df.loc[tr_idx], df.loc[te_idx])
        if model == "naive":
            est = fte["est_from_ppm2"].where(df.loc[te_idx, "no_bedroom_title"].values == 0)
            p = est.fillna(fte["te_location"]).values
        else:
            p = fte["knn_mean"].values
    else:
        Xtr, Xte, cc = build(df, emb, tr_idx, te_idx, opts)
        ytr = df.loc[tr_idx, "y"].values
        if model in ("lgb", "cat", "xgb"):
            es = np.random.default_rng(SEED).random(len(Xtr)) < 0.1
            _, m = fit_predict(model, Xtr[~es].reset_index(drop=True), ytr[~es],
                               Xtr[es].reset_index(drop=True), cc, yva_es=ytr[es])
            p = predict_with(m, model, Xte, cc, Xtr)
        else:
            p, m = fit_predict(model, Xtr, ytr, Xte, cc)
        import joblib
        from config import MODELS
        joblib.dump({"model": m, "columns": list(Xtr.columns), "cat_cols": cc}, MODELS / f"{exp}.joblib")
    np.save(PREDS / f"{exp}__test.npy", p)
    r = metrics(df.loc[te_idx, "y"].values, p)
    print(f"[{exp}] TEST  MAPE {r['MAPE']:.2f}  MdAPE {r['MdAPE']:.2f}  R2log {r['R2_log']:.3f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--final", action="store_true", help="apmokyti ant viso train ir prognozuoti test")
    a = ap.parse_args()
    if a.list or not a.exp:
        print("\n".join(f"{k:14s} {v[0]:7s} {'+'.join(sorted(v[1]))}" for k, v in EXPS.items()))
    else:
        for e in a.exp:
            run_final(e) if a.final else run(e)

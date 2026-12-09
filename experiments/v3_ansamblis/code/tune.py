"""
LightGBM hiperparametrų derinimas su Optuna (tikslas — vidutinis 5-fold CV MAPE).
Fold'ų požymių matricos apskaičiuojamos vieną kartą ir kešuojamos, todėl bandymai greiti.
Rezultatas: reports/best_params_lgb.json (naudoja eksperimentai su opcija "tuned").

    python models/tune.py --trials 40
    python models/tune.py --trials 40 --budget 150   # dalimis: tęsia iš data/processed/optuna_lgb.db
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import REPORTS, SEED, N_FOLDS
from train import load_all, build, fit_gbdt, predict_gbdt, metrics, ALL

N_TUNE = int(os.environ.get("TUNE_FOLDS", 3))   # derinimui naudojami pirmi N fold'ų (greičiau); galutinis vertinimas — 5


def fold_matrices(exp_opts, budget):
    """Fold'ų požymių matricos (kešuojamos; kelias keičiamas TUNE_CACHE kintamuoju)."""
    import joblib
    from pathlib import Path
    from config import PROC
    cache = Path(os.environ.get("TUNE_CACHE", PROC / "tune_folds.joblib"))
    folds = joblib.load(cache) if cache.exists() else []
    if len(folds) == N_FOLDS:
        return folds
    df, emb, txt = load_all()
    trv = df[~df["is_test"]]
    t0 = time.time()
    for k in range(len(folds), N_FOLDS):
        tr_idx = trv.index[trv["fold"] != k]
        tr_idx = tr_idx[df.loc[tr_idx, "noise"].values == 0] if "clean" in exp_opts else tr_idx
        va_idx = trv.index[trv["fold"] == k]
        Xtr, Xva, cc = build(df, emb, txt, tr_idx, va_idx, exp_opts)
        folds.append((Xtr, df.loc[tr_idx, "y"].values, Xva, df.loc[va_idx, "y"].values, cc))
        joblib.dump(folds, cache)
        print(f"fold {k} matrica paruošta ({time.time() - t0:.0f}s)", flush=True)
        if time.time() - t0 > budget * 0.6 and len(folds) < N_FOLDS:
            return None
    return folds


def main(trials: int, budget: float = 1e9, exp_opts=ALL | {"clean"}):
    import optuna
    from pathlib import Path
    from config import PROC
    t_start = time.time()
    folds = fold_matrices(exp_opts, budget)
    if folds is None:
        print("matricos dar ruošiamos — paleiskite dar kartą")
        return

    def objective(trial):
        params = dict(
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
            num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 80, log=True),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.2, 0.9),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            min_split_gain=trial.suggest_float("min_split_gain", 0.0, 0.05),
            cat_smooth=trial.suggest_float("cat_smooth", 1, 100, log=True),
            max_bin=trial.suggest_categorical("max_bin", [127, 255, 511]),
        )
        scores = []
        for i, (Xtr, ytr, Xva, yva, cc) in enumerate(folds[:N_TUNE]):
            es = np.random.default_rng(SEED).random(len(Xtr)) < 0.1
            m = fit_gbdt("lgb", Xtr[~es].reset_index(drop=True), ytr[~es], Xtr[es].reset_index(drop=True),
                         ytr[es], cc, params, SEED)
            scores.append(metrics(yva, predict_gbdt(m, "lgb", Xva, cc, Xtr))["MAPE"])
            trial.report(float(np.mean(scores)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = f"sqlite:///{Path(os.environ.get('OPTUNA_DB', PROC / 'optuna_lgb.db')).as_posix()}"
    try:   # seed priklauso nuo jau atliktų bandymų — tęsiant neatkartojami tie patys parametrai
        n_prev = len(optuna.load_study(study_name="lgb", storage=storage).trials)
    except KeyError:
        n_prev = 0
    study = optuna.create_study(direction="minimize", study_name="lgb", load_if_exists=True, storage=storage,
                                sampler=optuna.samplers.TPESampler(seed=SEED + n_prev, n_startup_trials=8),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    if len(study.trials) == 0:
        study.enqueue_trial(dict(learning_rate=0.02, num_leaves=63, min_child_samples=15, colsample_bytree=0.5,
                                 subsample=0.8, reg_lambda=1.0, reg_alpha=1e-3, min_split_gain=0.0, cat_smooth=20,
                                 max_bin=255))     # numatytieji parametrai — atskaitos taškas
    done = len([t for t in study.trials if t.state.is_finished()])
    left = trials - done
    if left <= 0:
        print("visi bandymai atlikti")
    else:
        remaining = budget - (time.time() - t_start)
        study.optimize(objective, n_trials=left, timeout=max(remaining - 60, 1),   # vienas bandymas trunka iki ~1 min
                       callbacks=[lambda s, t: print(
                           f"trial {t.number:3d}  {t.state.name:8s} MAPE {t.value if t.value else float('nan'):.3f}"
                           f"  geriausias {s.best_value:.3f}", flush=True)])
    (REPORTS / "best_params_lgb.json").write_text(json.dumps(study.best_params, indent=2))
    study.trials_dataframe().to_csv(REPORTS / "optuna_lgb_trials.csv", index=False)
    print("geriausi parametrai:", study.best_params, "MAPE", round(study.best_value, 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--budget", type=float, default=1e9, help="sekundės vienam paleidimui (tęsiama vėliau)")
    a = ap.parse_args()
    main(a.trials, a.budget)

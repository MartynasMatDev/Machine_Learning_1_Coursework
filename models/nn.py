"""
Pagrindinis modelis — daugiamodalis neuroninis tinklas (PyTorch).

Įvestis:
  • lentelės šaka: skaitiniai požymiai (plotai, kambariai, `features` žymos, aprašymo požymiai,
    TF-IDF SVD komponentės, geografija, vietovių kodavimai) + kategorijų embedding'ai
  • nuotraukų požymiai: CLIP zero-shot objektai / vaizdai, lemiantys kainą (baseinas, jūros vaizdas,
    sodas, marmurinė vonia, moderni virtuvė, golfas …), kambarių tipai ir jų kokybė, K-means spalvų paletė
  • nuotraukų šaka: iki 16 CLIP embedding'ų, sujungiamų dėmesio (gated attention MIL) sluoksniu —
    tinklas pats išmoksta, kurios nuotraukos svarbiausios kainai
Nuostoliai: tiesiogiai MAPE = mean(|exp(ŷ − y) − 1|), y = log(kaina). Early stopping pagal vidinį 10 %
pjūvį. Galutinė prognozė — 3 seed'ų vidurkis.

    python models/nn.py                       # 5-fold CV (nn_main) → reports/results.csv
    python models/nn.py --exp nn_main nn_be_nuotrauku   # + palyginimas be nuotraukų
    python models/nn.py --final               # apmokyti ant viso train, įvertinti test, išsaugoti → models/main/
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, REPORTS, MODELS, SEED, N_FOLDS, N_JOBS, USE_GPU
from features import load_all, build, metrics, Prep, PREDS, ALL, TAB, TEXT_MODELS

NN_DIR = PROC / "nn"
MAIN = MODELS / "main"
BUDGET = float(os.environ.get("BUDGET", 1e9))   # sek.; virš jo nauji fold'ai nepradedami
K_IMG = 16

NN_EXPS = {
    #                  požymių grupės               nuotraukų šaka
    "nn_main":         dict(opts=ALL | {"clean"}, images=True),
    "nn_be_nuotrauku": dict(opts=TAB | {"clean"}, images=False),     # palyginimui: tik lentelė + tekstas
}
HP = dict(epochs=200, batch=256, lr=2e-3, wd=1e-4, dropout=0.2, patience=25, seeds=[42, 7, 2024])


def ensure_image_arrays(k: int = K_IMG):
    """(N, k, 512) nuotraukų embedding'ai + kaukė. Repozitorijoje laikoma 2 dalimis (< 100 MB GitHub limitas);
    jei nėra nei vieno, nei dalių — sukuriama iš data/processed/clip_parts (img_clip.py rezultatas)."""
    full = NN_DIR / "clip_img_emb.npy"
    shards = sorted(NN_DIR.glob("clip_img_emb_part*.npy"))
    if not full.exists():
        if shards:
            np.save(full, np.concatenate([np.load(s) for s in shards]))
        else:
            refs = pd.read_csv(PROC / "clip_mean_emb_refs.csv")["reference"].map(str)
            E = np.zeros((len(refs), k, 512), np.float16)
            M = np.zeros((len(refs), k), bool)
            for i, r in enumerate(refs):
                e = np.load(PROC / "clip_parts" / f"{r}.npz")["emb"][:k]
                E[i, :len(e)], M[i, :len(e)] = e, True
            NN_DIR.mkdir(exist_ok=True)
            np.save(full, E)
            np.save(NN_DIR / "clip_img_mask.npy", M)
    if not shards:                                   # dalys GitHub'ui
        E = np.load(full, mmap_mode="r")
        h = len(E) // 2
        np.save(NN_DIR / "clip_img_emb_part0.npy", E[:h])
        np.save(NN_DIR / "clip_img_emb_part1.npy", E[h:])


def image_arrays(df: pd.DataFrame):
    ensure_image_arrays()
    E = np.load(NN_DIR / "clip_img_emb.npy", mmap_mode="r")
    M = np.load(NN_DIR / "clip_img_mask.npy")
    refs = pd.read_csv(PROC / "clip_mean_emb_refs.csv")["reference"].map(str)
    pos = df["reference"].map(pd.Series(np.arange(len(refs)), index=refs.values))
    return E, M, pos.fillna(-1).astype(int).values


# ---------------------------------------------------------------- modelis
def make_model(n_num, cards, use_img, dropout):
    import torch
    import torch.nn as nn

    class AttnPool(nn.Module):
        """Gated attention MIL (Ilse et al., 2018): svertinis nuotraukų vidurkis su išmoktais svoriais."""
        def __init__(self, d=512, h=128):
            super().__init__()
            self.V, self.U, self.w = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, 1)
            self.proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.SiLU(), nn.Dropout(dropout))

        def forward(self, x, m):                                   # x: (B, K, 512), m: (B, K)
            a = self.w(torch.tanh(self.V(x)) * torch.sigmoid(self.U(x))).squeeze(-1)
            a = a.masked_fill(~m, -1e4)
            w = torch.softmax(a, 1) * m.any(1, keepdim=True)        # be nuotraukų → nuliai
            return self.proj((w.unsqueeze(-1) * x).sum(1)), w

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(c, min(16, (c + 1) // 2)) for c in cards])
            d_emb = sum(e.embedding_dim for e in self.embs)
            self.tab = nn.Sequential(nn.Linear(n_num + d_emb, 512), nn.BatchNorm1d(512), nn.SiLU(), nn.Dropout(dropout),
                                     nn.Linear(512, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(dropout))
            self.img = AttnPool() if use_img else None
            d = 256 + (128 if use_img else 0)
            self.head = nn.Sequential(nn.Linear(d, 128), nn.SiLU(), nn.Dropout(dropout / 2), nn.Linear(128, 1))

        def forward(self, num, cat, img=None, msk=None):
            h = [self.tab(torch.cat([num] + [e(cat[:, i]) for i, e in enumerate(self.embs)], 1))]
            if self.img is not None:
                h.append(self.img(img, msk)[0])
            return self.head(torch.cat(h, 1)).squeeze(-1)

    return Net()


def mape_loss(p, y):
    import torch
    return (torch.exp(torch.clamp(p - y, -4, 4)) - 1).abs().mean()


# ---------------------------------------------------------------- mokymas
def fit_predict(spec, df, tr_idx, va_idx, seeds=None, save_to=None):
    """Apmoko tinklą (keli seed'ai) ant tr_idx ir grąžina log-prognozes va_idx eilutėms."""
    import torch
    torch.set_num_threads(N_JOBS)
    dev = torch.device("cuda" if USE_GPU and torch.cuda.is_available() else "cpu")
    opts = spec["opts"]
    if "clean" in opts:
        tr_idx = tr_idx[df.loc[tr_idx, "noise"].values == 0]
    Xtr, Xva, cc = build(df, tr_idx, va_idx, opts)
    prep = Prep().fit(Xtr, cc)
    ntr, ctr = prep.transform(Xtr)
    nva, cva = prep.transform(Xva)
    y = df.loc[tr_idx, "y"].values.astype(np.float32)
    y_mu = float(y.mean())

    img = None
    if spec["images"]:
        E, M, pos = image_arrays(df)
        img = (E, M, pos[np.asarray(tr_idx)], pos[np.asarray(va_idx)])

    def batch_tensors(rows, num, cat, which):
        b = [torch.from_numpy(num[rows]), torch.from_numpy(cat[rows]).long()]
        if img is not None:
            E, M, ptr, pva = img
            p = (ptr if which == "tr" else pva)[rows]
            e = np.zeros((len(rows), E.shape[1], E.shape[2]), np.float32)
            m = np.zeros((len(rows), E.shape[1]), bool)
            ok = p >= 0
            e[ok] = E[p[ok]].astype(np.float32)
            m[ok] = M[p[ok]]
            b += [torch.from_numpy(e), torch.from_numpy(m)]
        else:
            b += [None, None]
        return [x.to(dev) if x is not None else None for x in b]

    preds, states = [], []
    for s in (seeds or HP["seeds"]):
        torch.manual_seed(s)
        rng = np.random.default_rng(s)
        es = rng.random(len(y)) < 0.1
        fit_rows, es_rows = np.where(~es)[0], np.where(es)[0]
        net = make_model(ntr.shape[1], prep.card(), spec["images"], HP["dropout"]).to(dev)
        with torch.no_grad():
            net.head[-1].bias.fill_(y_mu)
        opt = torch.optim.AdamW(net.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
        n_b = int(np.ceil(len(fit_rows) / HP["batch"]))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=HP["lr"], total_steps=HP["epochs"] * n_b, pct_start=0.1)
        best, best_state, bad = np.inf, None, 0
        for ep in range(HP["epochs"]):
            net.train()
            for b in np.array_split(rng.permutation(fit_rows), n_b):
                num, cat, e, m = batch_tensors(b, ntr, ctr, "tr")
                loss = mape_loss(net(num, cat, e, m), torch.from_numpy(y[b]).to(dev))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                sched.step()
            net.eval()
            with torch.no_grad():
                pe = net(*batch_tensors(es_rows, ntr, ctr, "tr")).cpu().numpy()
            score = np.mean(np.abs(np.exp(pe - y[es_rows]) - 1))
            if score < best - 1e-4:
                best, bad = score, 0
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= HP["patience"]:
                    break
        net.load_state_dict(best_state)
        states.append(best_state)
        net.eval()
        out = []
        with torch.no_grad():
            for b in np.array_split(np.arange(len(nva)), max(1, len(nva) // 1024)):
                out.append(net(*batch_tensors(b, nva, cva, "va")).cpu().numpy())
        preds.append(np.concatenate(out))
        print(f"    seed {s}: epochų {ep + 1}, vidinis MAPE {100 * best:.2f}", flush=True)
    if save_to:                     # svoriai + normalizavimas + architektūros parametrai
        torch.save({"states": states, "prep": prep, "n_num": int(ntr.shape[1]), "cards": prep.card(),
                    "images": bool(spec["images"]), "dropout": HP["dropout"], "opts": sorted(opts),
                    "columns": list(Xtr.columns), "cat_cols": list(cc), "hp": HP}, save_to)
    return np.mean(preds, 0)


# ---------------------------------------------------------------- įkėlimas / prognozė (predict.py)
def load_saved(path):
    """Įkelia išsaugotą tinklą: grąžina (bundle, [tinklai eval režimu])."""
    import torch
    b = torch.load(path, map_location="cpu", weights_only=False)
    nets = []
    for st in b["states"]:
        net = make_model(b["n_num"], b["cards"], b["images"], b["dropout"])
        net.load_state_dict(st)
        nets.append(net.eval())
    return b, nets


def predict_saved(bundle, nets, Xva, img=None):
    """Prognozė išsaugotu tinklu. img = (E (n, 16, 512), M (n, 16)) arba None."""
    import torch
    num, cat = bundle["prep"].transform(Xva.reindex(columns=bundle["columns"]))
    args = [torch.from_numpy(num), torch.from_numpy(cat).long()]
    if bundle["images"]:
        E, M = img
        args += [torch.from_numpy(np.asarray(E, np.float32)), torch.from_numpy(np.asarray(M, bool))]
    with torch.no_grad():
        return np.mean([net(*args).numpy() for net in nets], 0)


# ---------------------------------------------------------------- CV / final
def save_result(res):
    out = REPORTS / "results.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    old = old[~((old["exp"] == res["exp"]) & (old["eval"] == res["eval"]))] if len(old) else old
    pd.concat([old, pd.DataFrame([res])]).to_csv(out, index=False)


def run(exp, df):
    spec = NN_EXPS[exp]
    t0 = time.time()
    trv = df[~df["is_test"]]
    oof = np.full(len(df), np.nan)
    for k in range(N_FOLDS):
        f = PREDS / f"{exp}__fold{k}.npy"
        tr_idx, va_idx = trv.index[trv["fold"] != k], trv.index[trv["fold"] == k]
        if f.exists():                              # pratęsimas po nutrūkimo
            oof[va_idx] = np.load(f)
            continue
        if time.time() - t0 > BUDGET:
            print(f"[{exp}] laiko biudžetas baigėsi; paleiskite dar kartą")
            return
        p = fit_predict(spec, df, tr_idx, va_idx)
        oof[va_idx] = p
        np.save(f, p)
        print(f"  [{exp}] fold {k}: MAPE {metrics(df.loc[va_idx, 'y'].values, p)['MAPE']:.2f} ({time.time() - t0:.0f}s)",
              flush=True)
    mask = ~df["is_test"].values
    np.savez(PREDS / f"{exp}.npz", oof=oof)
    res = {"exp": exp, "eval": "CV", "opts": "+".join(sorted(spec["opts"])) + ("+images" if spec["images"] else ""),
           **metrics(df["y"].values[mask], oof[mask]), "sec": round(time.time() - t0)}
    save_result(res)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)


def run_final(exp, df):
    """Apmoko ant VISŲ ne-test eilučių, įvertina atidėtą test rinkinį ir išsaugo svorius:
    nn_main → models/main/, kiti (pvz. nn_be_nuotrauku) → models/<exp>/ (tas pats formatas, kurį įkelia backend'as)."""
    spec = NN_EXPS[exp]
    t0 = time.time()
    tr_idx, te_idx = df.index[~df["is_test"]], df.index[df["is_test"]]
    out_dir = model_dir(exp)
    out_dir.mkdir(exist_ok=True)
    save_to = out_dir / "nn_main.pt"
    p = fit_predict(spec, df, tr_idx, te_idx, save_to=save_to)
    np.save(PREDS / f"{exp}__test.npy", p)
    r = metrics(df.loc[te_idx, "y"].values, p)
    save_result({"exp": exp, "eval": "test", "opts": "+".join(sorted(spec["opts"])) + ("+images" if spec["images"] else ""),
                 **r, "sec": round(time.time() - t0)})
    print(f"[{exp}] TEST  MAPE {r['MAPE']:.2f}  MdAPE {r['MdAPE']:.2f}  R2log {r['R2_log']:.3f} ({time.time() - t0:.0f}s)")
    export_state(df, r, exp)


def model_dir(exp):
    return MAIN if exp == "nn_main" else MAIN.parent / exp


def export_state(df, test_metrics, exp="nn_main"):
    """Viskas, ko reikia prognozei be mokymo duomenų perskaičiavimo → models/<dir>/state.joblib."""
    out_dir = model_dir(exp)
    import joblib, sklearn, torch
    keep = ["reference", "y", "noise", "type", "title_kind", "location", "loc1", "loc2", "municipality",
            "area_main"]
    tr = df.loc[~df["is_test"], [c for c in keep if c in df]].reset_index(drop=True)
    state = {"train_df": tr, "vec": TEXT_MODELS.get("vec"), "svd": TEXT_MODELS.get("svd"),
             "tag_vocab": json.loads((PROC / "feature_tags.json").read_text(encoding="utf-8")),
             "prompt_emb": np.load(PROC / "clip_prompt_emb.npy")}
    joblib.dump(state, out_dir / "state.joblib", compress=3)
    manifest = {"model": exp, "created": time.strftime("%Y-%m-%d %H:%M"),
                "test": {k: round(float(v), 4) for k, v in test_metrics.items()},
                "n_train": int(len(tr)), "hp": HP,
                "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                             "torch": torch.__version__}}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for f in sorted(out_dir.iterdir()):
        print(f"  models/{out_dir.name}/{f.name:16s} {f.stat().st_size / 2**20:6.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["nn_main"])
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    data = load_all()
    for e in a.exp:
        run_final(e, data) if a.final else run(e, data)

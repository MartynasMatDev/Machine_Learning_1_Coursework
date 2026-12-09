"""
Neuroniniai tinklai (PyTorch), tie patys fold'ai ir nuo fold'o priklausantys požymiai kaip train.py.

  nn_mlp    lentelės požymiai (+ CLIP PCA) + kategorijų embedding'ai → MLP
  nn_huber  tas pats kaip nn_mlp, bet Huber nuostoliai log skalėje
  nn_multi  daugiamodalis: lentelės šaka + nuotraukų šaka su dėmesio (attention) sujungimu
            per iki 16 CLIP embedding'ų + teksto šaka per visą TF-IDF vektorių → bendras MLP
  nn_img    lentelės šaka + nuotraukų dėmesio šaka (be teksto šakos)

Nuostoliai: tiesiogiai MAPE = mean(|exp(ŷ − y) − 1|), y = log(kaina) (pasirinktinai Huber).
Early stopping pagal vidinį 10 % pjūvį iš train dalies (ne pagal validacijos fold'ą).

    python models/nn.py --exp nn_mlp nn_multi           # 5-fold CV → reports/results.csv
    python models/nn.py --final --exp nn_mlp nn_multi   # apmokyti ant viso train, prognozuoti test
Reikia: pip install torch. Nuotraukų šakai — data/processed/nn/ (repozitorijoje 2 dalimis, sujungiama automatiškai).
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, REPORTS, SEED, N_FOLDS, N_JOBS, USE_GPU
from train import load_all, build, metrics, PREDS, SEL, BUDGET

NN_DIR = PROC / "nn"
NN_EXPS = {
    #           požymių opcijos              nuotraukų šaka  teksto šaka  nuostoliai
    "nn_mlp":   dict(opts=SEL | {"clean"}, images=False, text=False, loss="mape"),
    "nn_huber": dict(opts=SEL | {"clean"}, images=False, text=False, loss="huber"),
    "nn_multi": dict(opts=(SEL - {"emb"}) | {"clean"}, images=True, text=True, loss="mape"),
    "nn_img":   dict(opts=(SEL - {"emb"}) | {"clean"}, images=True, text=False, loss="mape"),
}
HP = dict(epochs=200, batch=256, lr=2e-3, wd=1e-4, dropout=0.2, patience=25, seeds=[42, 7, 2024])


# ---------------------------------------------------------------- duomenų paruošimas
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


def ensure_image_arrays(k: int = 16):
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
def make_model(n_num, cards, use_img, n_txt, dropout):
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
            d = 256
            self.img = AttnPool() if use_img else None
            d += 128 if use_img else 0
            self.txt = nn.Sequential(nn.Linear(n_txt, 64), nn.SiLU(), nn.Dropout(0.5)) if n_txt else None
            d += 64 if n_txt else 0
            self.head = nn.Sequential(nn.Linear(d, 128), nn.SiLU(), nn.Dropout(dropout / 2), nn.Linear(128, 1))

        def forward(self, num, cat, img=None, msk=None, txt=None):
            h = [self.tab(torch.cat([num] + [e(cat[:, i]) for i, e in enumerate(self.embs)], 1))]
            if self.img is not None:
                h.append(self.img(img, msk)[0])
            if self.txt is not None:
                h.append(self.txt(txt))
            return self.head(torch.cat(h, 1)).squeeze(-1)

    return Net()


def _loss(kind, p, y):
    import torch
    if kind == "mape":
        return (torch.exp(torch.clamp(p - y, -4, 4)) - 1).abs().mean()
    return torch.nn.functional.huber_loss(p, y, delta=0.3)


def fit_predict(spec, df, emb, txt, tr_idx, va_idx, seeds=None):
    """Apmoko tinklą (keli seed'ai) ant tr_idx ir grąžina log-prognozes va_idx eilutėms."""
    import torch
    torch.set_num_threads(N_JOBS)
    dev = torch.device("cuda" if USE_GPU and torch.cuda.is_available() else "cpu")
    opts = spec["opts"]
    if "clean" in opts:
        tr_idx = tr_idx[df.loc[tr_idx, "noise"].values == 0]
    Xtr, Xva, cc = build(df, emb, txt, tr_idx, va_idx, opts)
    prep = Prep().fit(Xtr, cc)
    ntr, ctr = prep.transform(Xtr)
    nva, cva = prep.transform(Xva)
    y = df.loc[tr_idx, "y"].values.astype(np.float32)
    y_mu = float(y.mean())

    img = None
    if spec["images"]:
        E, M, pos = image_arrays(df)
        img = (E, M, pos[np.asarray(tr_idx)], pos[np.asarray(va_idx)])
    T_tr = T_va = None
    if spec["text"] and txt is not None:
        T_tr, T_va = txt[np.asarray(tr_idx)], txt[np.asarray(va_idx)]

    def batch_tensors(rows, num, cat, which, T):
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
        b.append(torch.from_numpy(T[rows].toarray()) if T is not None else None)
        return [x.to(dev) if x is not None else None for x in b]

    preds = []
    for s in (seeds or HP["seeds"]):
        torch.manual_seed(s)
        rng = np.random.default_rng(s)
        es = rng.random(len(y)) < 0.1
        fit_rows, es_rows = np.where(~es)[0], np.where(es)[0]
        net = make_model(ntr.shape[1], prep.card(), spec["images"], T_tr.shape[1] if T_tr is not None else 0,
                         HP["dropout"])
        net.to(dev)
        with torch.no_grad():
            net.head[-1].bias.fill_(y_mu)
        opt = torch.optim.AdamW(net.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
        steps = HP["epochs"] * int(np.ceil(len(fit_rows) / HP["batch"]))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=HP["lr"], total_steps=steps, pct_start=0.1)
        best, best_state, bad = np.inf, None, 0
        for ep in range(HP["epochs"]):
            net.train()
            for b in np.array_split(rng.permutation(fit_rows), int(np.ceil(len(fit_rows) / HP["batch"]))):
                num, cat, e, m, t = batch_tensors(b, ntr, ctr, "tr", T_tr)
                loss = _loss(spec["loss"], net(num, cat, e, m, t), torch.from_numpy(y[b]).to(dev))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                sched.step()
            net.eval()
            with torch.no_grad():
                num, cat, e, m, t = batch_tensors(es_rows, ntr, ctr, "tr", T_tr)
                pe = net(num, cat, e, m, t).cpu().numpy()
            score = np.mean(np.abs(np.exp(pe - y[es_rows]) - 1))
            if score < best - 1e-4:
                best, bad = score, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= HP["patience"]:
                    break
        net.load_state_dict(best_state)
        net.eval()
        out = []
        with torch.no_grad():
            for b in np.array_split(np.arange(len(nva)), max(1, len(nva) // 1024)):
                num, cat, e, m, t = batch_tensors(b, nva, cva, "va", T_va)
                out.append(net(num, cat, e, m, t).cpu().numpy())
        preds.append(np.concatenate(out))
        print(f"    seed {s}: epochų {ep + 1}, vidinis MAPE {100 * best:.2f}", flush=True)
    return np.mean(preds, 0)


# ---------------------------------------------------------------- CV / final (kaip train.py)
def run(exp, data):
    spec = NN_EXPS[exp]
    df, emb, txt = data
    t0 = time.time()
    trv = df[~df["is_test"]]
    oof = np.full(len(df), np.nan)
    for k in range(N_FOLDS):
        f = PREDS / f"{exp}__fold{k}.npy"
        tr_idx, va_idx = trv.index[trv["fold"] != k], trv.index[trv["fold"] == k]
        if f.exists():
            oof[va_idx] = np.load(f)
            continue
        if time.time() - t0 > BUDGET:
            print(f"[{exp}] laiko biudžetas baigėsi; paleiskite dar kartą")
            return
        p = fit_predict(spec, df, emb, txt, tr_idx, va_idx)
        oof[va_idx] = p
        np.save(f, p)
        print(f"  [{exp}] fold {k}: MAPE {metrics(df.loc[va_idx, 'y'].values, p)['MAPE']:.2f} ({time.time() - t0:.0f}s)",
              flush=True)
    mask = ~df["is_test"].values
    res = {"exp": exp, "model": "nn", "opts": "+".join(sorted(spec["opts"])) + ("+images" if spec["images"] else "")
           + ("+text_branch" if spec["text"] else ""), "params": json.dumps({"loss": spec["loss"], **HP}),
           **metrics(df["y"].values[mask], oof[mask]), "sec": round(time.time() - t0)}
    np.savez(PREDS / f"{exp}.npz", oof=oof)
    out = REPORTS / "results.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    old = old[old["exp"] != exp] if len(old) else old
    pd.concat([old, pd.DataFrame([res])]).to_csv(out, index=False)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}), flush=True)


def run_final(exp, data):
    df, emb, txt = data
    t0 = time.time()
    tr_idx, te_idx = df.index[~df["is_test"]], df.index[df["is_test"]]
    p = fit_predict(NN_EXPS[exp], df, emb, txt, tr_idx, te_idx)
    np.save(PREDS / f"{exp}__test.npy", p)
    r = metrics(df.loc[te_idx, "y"].values, p)
    print(f"[{exp}] TEST  MAPE {r['MAPE']:.2f}  MdAPE {r['MdAPE']:.2f}  R2log {r['R2_log']:.3f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["nn_mlp", "nn_multi"])
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    data = load_all()
    for e in a.exp:
        run_final(e, data) if a.final else run(e, data)

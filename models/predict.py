"""
Kainos prognozė naujam objektui pagrindiniu modeliu — neuroniniu tinklu iš models/main/.

    from predict import Predictor                  # (iš models/ aplanko arba sys.path)
    model = Predictor()                            # įkeliama vieną kartą
    model.predict_one({
        "location": "Nueva Andalucía, Costa del Sol",
        "title": "3 Bedroom Apartment",
        "bedrooms": 3, "bathrooms": 2, "indoor": 120, "outdoor": 40,
        "features": ["Private Terrace", "Communal Pool", "Sea Views"],
        "description": "Bright apartment with sea views ...",
    }, images=["foto1.jpg", "foto2.jpg"])
    → {"price": 512345.0, "price_low": …, "price_high": …, "type": "apartment", "image_features": {…}}

Komandinė eilutė:
    python models/predict.py --json objektas.json [--images a.jpg b.jpg ...]

Laukai (privalomi tik location ir title):
  location     „Vietovė, Regionas“ kaip duomenų rinkinyje (pvz. "Estepona, Costa del Sol")
  title        „N Bedroom <tipas>“ (pvz. "4 Bedroom Detached Villa") arba tipas be miegamųjų
               („Plot“, „Commercial Property“ …)
  bedrooms, bathrooms, indoor (pastato plotas m²), outdoor (sklypo / terasos plotas m²)
  features     žymų sąrašas arba "a|b|c"
  description  aprašymas anglų kalba
Nuotraukos (pirmos 16): failų keliai ARBA iš anksto apskaičiuoti požymiai
  {"emb": (n, 512) CLIP embedding'ai, "colors": {col_*: …}}.
Nuotraukoms iš failų reikia models/clip/clip_vision.onnx (python models/download_data.py).
Be nuotraukų modelis veikia, bet tiksliau su jomis.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import MODELS

MAIN = MODELS / "main"
K_IMG = 16


class Predictor:
    def __init__(self, path: Path | str = MAIN, verbose: bool = True):
        import joblib
        from nn import load_saved
        t0 = time.time()
        self.path = Path(path)
        if not (self.path / "nn_main.pt").exists():
            raise FileNotFoundError(f"{self.path / 'nn_main.pt'} nerasta — paleiskite: python models/nn.py --final")
        st = joblib.load(self.path / "state.joblib")
        self.train_df, self.vec, self.svd = st["train_df"], st["vec"], st["svd"]
        self.tag_vocab, self.T = st["tag_vocab"], st["prompt_emb"]
        self.bundle, self.nets = load_saved(self.path / "nn_main.pt")
        man = self.path / "manifest.json"
        self.manifest = json.loads(man.read_text()) if man.exists() else {}
        self._clip_sess = None
        if verbose:
            m = self.manifest.get("test", {}).get("MAPE")
            print(f"Predictor: nn_main ({len(self.nets)} seed'ai) įkeltas per {time.time() - t0:.1f}s"
                  + (f", test MAPE {m:.2f} %" if m else ""))

    # ------------------------------------------------------------ įvestis → eilutės požymiai
    def _rows(self, items: list[dict]) -> pd.DataFrame:
        from prepare import row_features, HAS_BEDROOM
        d = pd.DataFrame([{
            "reference": str(it.get("reference", f"new_{i}")), "location": it.get("location"),
            "title": it.get("title", ""), "bedrooms": it.get("bedrooms"), "bathrooms": it.get("bathrooms"),
            "indoor": it.get("indoor"), "outdoor": it.get("outdoor"),
            "features": "|".join(it["features"]) if isinstance(it.get("features"), (list, tuple)) else it.get("features"),
        } for i, it in enumerate(items)])
        for c in ("bedrooms", "bathrooms", "indoor", "outdoor"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
        nb = ~d["title"].map(str).str.contains(HAS_BEDROOM, regex=True)
        d["no_bedroom_title"] = nb.astype(int)
        d.loc[nb, "bedrooms"] = 0                                  # kaip mokyme
        # sklypai su vienu plotu: duomenų rinkinyje jis yra „indoor“ lauke
        land = nb & d["title"].map(str).str.contains(r"^(?:Plot|Land|Farm|Finca|Country)", regex=True)
        move = land & d["indoor"].isna() & d["outdoor"].notna()
        d.loc[move, "indoor"], d.loc[move, "outdoor"] = d.loc[move, "outdoor"], np.nan
        desc = pd.Series([str(it.get("description") or "") for it in items], index=d.index)
        return row_features(d, self.tag_vocab, desc)

    def _images(self, images, n):
        """→ (nuotraukų požymių lentelė: CLIP objektai / kambariai / kokybė + spalvų paletė, (E, M) tinklui)."""
        from img_clip import property_scores, embed_paths, session
        from img_colors import process_property
        rows = []
        E = np.zeros((n, K_IMG, 512), np.float32)
        M = np.zeros((n, K_IMG), bool)
        for i in range(n):
            imgs = images[i] if images is not None and i < len(images) else None
            r = {}
            if isinstance(imgs, dict):                             # iš anksto apskaičiuota
                emb = np.asarray(imgs.get("emb", np.zeros((0, 512))), np.float16)[:K_IMG]
                r.update(imgs.get("colors") or {})
            elif imgs:                                             # failų keliai
                if self._clip_sess is None:
                    self._clip_sess = session("clip_vision.onnx")
                paths = [str(p) for p in imgs]
                emb = embed_paths(paths, self._clip_sess)
                r.update({k: v for k, v in process_property(("new", paths)).items() if k != "reference"})
            else:
                emb = np.zeros((0, 512), np.float16)
            if len(emb):                                           # be nuotraukų — NaN, kaip mokyme
                r.update(property_scores(emb, self.T)[0])
            E[i, :len(emb)], M[i, :len(emb)] = emb.astype(np.float32), True
            rows.append(r)
        return pd.DataFrame(rows), (E, M)

    # ------------------------------------------------------------ prognozė
    def predict(self, items: list[dict], images: list | None = None) -> list[dict]:
        from features import build_va
        from nn import predict_saved
        new = self._rows(items)
        img_rows, EM = self._images(images, len(items))
        for c in img_rows:
            new[c] = img_rows[c].values
        if self.svd is not None:
            S = self.svd.transform(self.vec.transform(new["description"].fillna("").values).astype(np.float32))
            for j in range(S.shape[1]):
                new[f"svd_{j}"] = S[:, j].astype(np.float32)
        n_tr = len(self.train_df)
        df = pd.concat([self.train_df, new], ignore_index=True)    # vietovių kodavimai skaičiuojami iš train
        tr_idx = pd.RangeIndex(0, n_tr)
        if "clean" in self.bundle["opts"]:
            tr_idx = tr_idx[self.train_df["noise"].values == 0]
        new_idx = pd.RangeIndex(n_tr, n_tr + len(new))
        Xva, _ = build_va(df, tr_idx, new_idx, set(self.bundle["opts"]))
        log_p = predict_saved(self.bundle, self.nets, Xva, img=EM)
        mape = self.manifest.get("test", {}).get("MAPE", 25.0) / 100
        out = []
        for i in range(len(items)):
            p = float(np.exp(log_p[i]))
            img_f = {k: round(float(v), 3) for k, v in img_rows.iloc[i].items() if pd.notna(v)} \
                if len(img_rows.columns) else {}
            out.append({"price": round(p), "price_low": round(p * (1 - mape)), "price_high": round(p * (1 + mape)),
                        "log_price": float(log_p[i]), "type": new["type"].iloc[i], "image_features": img_f})
        return out

    def predict_one(self, item: dict, images=None) -> dict:
        return self.predict([item], [images] if images is not None else None)[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="objekto JSON failas (žr. laukus viršuje)")
    ap.add_argument("--images", nargs="*", default=None, help="nuotraukų failai")
    ap.add_argument("--details", action="store_true", help="rodyti ir nuotraukų požymius")
    a = ap.parse_args()
    item = json.loads(Path(a.json).read_text(encoding="utf-8"))
    r = Predictor().predict_one(item, a.images)
    if not a.details:
        r.pop("image_features")
    print(json.dumps(r, indent=2, ensure_ascii=False))

"""
Modelio servisas: įkelia neuroninius tinklus (models/predict.py → Predictor; models/main/ ir, jei yra,
models/nn_be_nuotrauku/) vieną kartą, paruošia atidėtą test rinkinį (1 799 objektai) su išsaugotais nuotraukų
embedding'ais ir apskaičiuoja kiekvieno modelio gyvas test metrikas.
"""
from __future__ import annotations

import logging
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import SEGMENT_OF, SEGMENTS, build_catalog

log = logging.getLogger(__name__)

TITLE_RE = re.compile(r"^\s*(\d+)\s+Bedroom\s+(.+)$")
# CLIP objektai, kuriuos verta rodyti vartotojui (nuotraukose „pamatyta“)
HIGHLIGHT_OBJECTS = ["pool", "sea_view", "garden", "modern_kitchen", "luxury_living", "luxury_villa", "marble_bath",
                     "golf", "mountain_view", "terrace", "beach", "old_kitchen", "old_interior", "apartment_block",
                     "country_house", "plot_land", "aerial"]
ROOM_KEYS = ["exterior", "living", "kitchen", "bedroom", "bathroom", "pool_area", "sea_view", "floor_plan", "aerial",
             "street", "dining", "plot_land", "garden", "terrace"]


def _num(v):
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


def _ape(p, y):
    return np.abs(p - y) / y


class ModelService:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.ready = False
        self.load_seconds = None

    # ------------------------------------------------------------ įkėlimas
    def load(self):
        t0 = time.time()
        models_dir = self.root / "models"
        if str(models_dir) not in sys.path:
            sys.path.insert(0, str(models_dir))
        from predict import Predictor  # noqa: E402  (models/predict.py)

        self.predictor = Predictor(verbose=False)
        # Modelių registras: pagrindinis + kiti, jei jų svoriai įdėti į models/<id>/ (nn_main.pt + state.joblib,
        # tas pats formatas kaip models/main/). Ankstesnių versijų svorių repozitorijoje nėra.
        self.predictors = {"nn_main": self.predictor}
        for d in sorted(models_dir.iterdir()):
            if d.is_dir() and d.name not in ("main", "clip") and (d / "nn_main.pt").exists() and (d / "state.joblib").exists():
                try:
                    self.predictors[d.name] = Predictor(d, verbose=False)
                    log.info("papildomas modelis: %s", d.name)
                except Exception:                                   # pragma: no cover
                    log.exception("nepavyko įkelti models/%s", d.name)
        self.n_params = int(sum(p.numel() for p in self.predictor.nets[0].parameters()))
        self.clip_available = (models_dir / "clip" / "clip_vision.onnx").exists()

        proc = self.root / "data" / "processed"
        df = pd.read_parquet(proc / "base.parquet")
        self._options(df)
        test = df[df["is_test"]].reset_index(drop=True)
        self.test = test
        scores = pd.read_parquet(proc / "clip_scores.parquet")
        self.ref_dist = {k: np.sort(scores[f"clip_{k}_max"].dropna().values)
                         for k in HIGHLIGHT_OBJECTS if f"clip_{k}_max" in scores}
        self.test_pos = {r: i for i, r in enumerate(test["reference"])}

        # išsaugoti nuotraukų požymiai test objektams (embedding'ai + spalvų paletė)
        colors = pd.read_parquet(proc / "colors.parquet").set_index("reference")
        refs = pd.read_csv(proc / "clip_mean_emb_refs.csv")["reference"].map(str)
        pos = pd.Series(np.arange(len(refs)), index=refs.values)
        nn_dir = proc / "nn"
        full = nn_dir / "clip_img_emb.npy"
        if full.exists():
            E = np.load(full, mmap_mode="r")
        else:
            E = np.concatenate([np.load(p, mmap_mode="r") for p in sorted(nn_dir.glob("clip_img_emb_part*.npy"))])
        M = np.load(nn_dir / "clip_img_mask.npy")
        self.test_images: list[dict | None] = []
        for r in test["reference"]:
            p = pos.get(r)
            if p is None:
                self.test_images.append(None)
                continue
            emb = np.asarray(E[p][M[p]], np.float16)
            c = colors.loc[r].to_dict() if r in colors.index else {}
            self.test_images.append({"emb": emb, "colors": {k: v for k, v in c.items() if pd.notna(v)}})
        del E

        items = [self._item_from_row(r) for r in test.itertuples()]
        with self.lock:
            full_out = self.predictor.predict(items, self.test_images)
            blind_out = self.predictor.predict(items, None)
        self.pred = np.array([o["log_price"] for o in full_out])
        self.pred_blind = np.array([o["log_price"] for o in blind_out])
        self.image_features = [o["image_features"] for o in full_out]
        # kiti įkelti modeliai (pvz. nn_be_nuotrauku) — tas pats test rinkinys
        self.preds = {"nn_main": self.pred}
        for mid, pr in self.predictors.items():
            if mid != "nn_main":
                with self.lock:
                    self.preds[mid] = np.array([o["log_price"] for o in pr.predict(items, self.test_images)])
        # palyginimas „be nuotraukų“: atskiras tinklas, jei jo svoriai yra, kitaip — pagrindinis su išjungta šaka
        self.pred_ref = self.preds.get("nn_be_nuotrauku", self.pred_blind)
        self.live = self._live_stats()
        self.catalog = build_catalog(self.root, self.live["models"])
        for m in self.catalog:
            m["live"] = m["id"] in self.predictors
        self.load_seconds = round(time.time() - t0, 2)
        self.ready = True
        log.info("modeliai %s įkelti per %.1fs; test MAPE %s", sorted(self.preds), self.load_seconds,
                 {k: v["metrics"]["MAPE"] for k, v in self.live["models"].items()})

    def _options(self, df: pd.DataFrame):
        loc = df["location"].value_counts()
        self.locations = [{"value": k, "count": int(v)} for k, v in loc.items()]
        kinds = df["title"].str.replace(r"^\d+\s+Bedroom\s+", "", regex=True).str.strip()
        kinds = kinds[~kinds.str.match(r"^\d")].value_counts()
        self.title_kinds = [{"value": k, "count": int(v)} for k, v in kinds.items() if v >= 3]
        tags = df["features"].dropna().str.split("|").explode().str.strip()
        tags = tags[tags != ""].value_counts()
        self.feature_tags = [{"value": k, "count": int(v)} for k, v in tags.items() if v >= 5]
        self.price_range = {"min": int(df["price"].min()), "median": int(df["price"].median()),
                            "max": int(df["price"].max())}

    @staticmethod
    def _item_from_row(r) -> dict:
        return dict(reference=r.reference, location=r.location, title=r.title, bedrooms=_num(r.bedrooms),
                    bathrooms=_num(r.bathrooms), indoor=_num(r.indoor), outdoor=_num(r.outdoor),
                    features=r.features if isinstance(r.features, str) else "",
                    description=r.description if isinstance(r.description, str) else "")

    # ------------------------------------------------------------ statistika
    def _stats(self, pred: np.ndarray) -> dict:
        y = self.test["price"].values.astype(float)
        p = np.exp(pred)
        ape = _ape(p, y)
        ly = np.log(y)
        r2 = 1 - np.sum((ly - pred) ** 2) / np.sum((ly - ly.mean()) ** 2)

        seg = self.test["type"].map(SEGMENT_OF).fillna("kita").values
        segments = {s: {"n": int((seg == s).sum()), "MAPE": round(float(100 * ape[seg == s].mean()), 2)}
                    for s in SEGMENTS}

        qs = np.quantile(y, np.linspace(0, 1, 11))
        dec = np.clip(np.searchsorted(qs, y, side="right") - 1, 0, 9)
        deciles = [{"decile": int(d + 1), "lo": int(qs[d]), "hi": int(qs[d + 1]),
                    "MAPE": round(float(100 * ape[dec == d].mean()), 2)} for d in range(10)]

        signed = 100 * (p - y) / y
        edges = list(range(-80, 81, 10))
        hist, _ = np.histogram(np.clip(signed, -79.9, 79.9), bins=edges)
        histogram = [{"from": edges[i], "to": edges[i + 1], "count": int(hist[i])} for i in range(len(hist))]

        scatter = [{"ref": r, "actual": int(a), "pred": int(round(b)), "segment": s}
                   for r, a, b, s in zip(self.test["reference"], y, p, seg)]
        return {
            "metrics": {"MAPE": round(float(100 * ape.mean()), 3), "MdAPE": round(float(100 * np.median(ape)), 3),
                        "R2_log": round(float(r2), 4), "MAE": round(float(np.abs(p - y).mean())),
                        "within10": round(float(100 * (ape <= 0.10).mean()), 1),
                        "within20": round(float(100 * (ape <= 0.20).mean()), 1),
                        "bias_median": round(float(np.median(signed)), 2)},
            "segments": segments, "deciles": deciles, "histogram": histogram, "scatter": scatter,
        }

    def _live_stats(self) -> dict:
        y = self.test["price"].values.astype(float)
        better = _ape(np.exp(self.pred), y) < _ape(np.exp(self.pred_ref), y)
        return {"n": int(len(y)), "models": {k: self._stats(v) for k, v in self.preds.items()},
                "reference": "nn_be_nuotrauku" if "nn_be_nuotrauku" in self.preds else "nn_main_blind",
                "photos_better_share": round(float(100 * better.mean()), 1)}

    def highlights(self, feats: dict, top: int = 6) -> dict:
        """Nuotraukų požymiai suprantama forma: kurie objektai ryškesni nei daugumoje skelbimų + kambarių sudėtis."""
        objs = []
        for k, dist in self.ref_dist.items():
            v = feats.get(f"clip_{k}_max")
            if v is None:
                continue
            objs.append({"key": k, "percentile": round(float(100 * np.searchsorted(dist, v) / len(dist)), 1)})
        objs.sort(key=lambda o: -o["percentile"])
        rooms = [{"key": k, "share": round(float(feats[f"room_frac_{k}"]), 3)} for k in ROOM_KEYS
                 if feats.get(f"room_frac_{k}")]
        rooms.sort(key=lambda r: -r["share"])
        q = feats.get("room_quality_index")
        return {"objects": objs[:top], "rooms": rooms, "quality_index": q}

    # ------------------------------------------------------------ test objektai
    def property_public(self, i: int, reveal: bool) -> dict:
        r = self.test.iloc[i]
        m = TITLE_RE.match(str(r["title"]))
        img = self.test_images[i]
        out = {
            "reference": r["reference"], "location": r["location"], "title": r["title"],
            "kind": m.group(2) if m else r["title"], "type": r["type"],
            "segment": SEGMENT_OF.get(r["type"], "kita"),
            "bedrooms": _num(r["bedrooms"]), "bathrooms": _num(r["bathrooms"]),
            "indoor": _num(r["indoor"]), "outdoor": _num(r["outdoor"]),
            "features": [t for t in str(r["features"] or "").split("|") if t],
            "description": r["description"] if isinstance(r["description"], str) else "",
            "n_images": int(len(img["emb"])) if img else 0,
            "geo": {"lat": _num(r.get("geo_lat")), "lon": _num(r.get("geo_lon"))},
            "image_highlights": self.highlights(self.image_features[i]) if img else None,
        }
        if reveal:
            actual = float(r["price"])
            p, pb = float(np.exp(self.pred[i])), float(np.exp(self.pred_ref[i]))
            out["actual"] = int(actual)
            out["prediction"] = {"price": round(p), "error_pct": round(100 * (p - actual) / actual, 2)}
            out["prediction_blind"] = {"price": round(pb), "error_pct": round(100 * (pb - actual) / actual, 2)}
        return out

    def random_index(self, rng: np.random.Generator, segment: str | None = None) -> int:
        idx = np.arange(len(self.test))
        if segment:
            seg = self.test["type"].map(SEGMENT_OF).fillna("kita").values
            idx = idx[seg == segment]
        return int(rng.choice(idx))

    # ------------------------------------------------------------ prognozė
    def encode_images(self, paths: list[str], names: list[str] | None = None) -> dict:
        """Nuotraukų failai → {"emb": (n, 512), "colors": {...}, "palettes": [...]} (CLIP ONNX + K-means paletė)."""
        from img_clip import embed_paths, session
        from img_colors import process_property, palette_details, MAX_IMGS
        with self.lock:
            if self.predictor._clip_sess is None:
                self.predictor._clip_sess = session("clip_vision.onnx")
            emb = embed_paths(paths, self.predictor._clip_sess)
        colors = {k: v for k, v in process_property(("new", paths)).items() if k != "reference"}
        # tos pačios paletės, iš kurių gauti `colors` (modelis naudoja pirmas MAX_IMGS nuotraukų)
        palettes = []
        for i, p in enumerate(paths[:MAX_IMGS]):
            d = palette_details(p)
            if d:
                palettes.append({"index": i, "name": (names or [None] * len(paths))[i], "swatches": d["swatches"],
                                 **{k: round(float(v), 4) for k, v in d["features"].items()}})
        return {"emb": np.asarray(emb, np.float16), "colors": colors, "palettes": palettes,
                "n_images": len(paths), "max_color_images": MAX_IMGS}

    @staticmethod
    def color_summary(images: dict) -> dict | None:
        """Paletės atsakymui: kiekvienos nuotraukos 5 spalvos + objekto vidurkiai (`col_*_mean`), kuriuos mato modelis."""
        if not images or not images.get("palettes"):
            return None
        c = images.get("colors") or {}
        groups = ["blue", "green", "white", "warm", "gray", "dark"]
        return {"images": images["palettes"],
                "groups": {g: round(float(c.get(f"col_{g}_mean", 0.0)), 4) for g in groups},
                "brightness": c.get("col_brightness_mean"), "saturation": c.get("col_saturation_mean"),
                "contrast": c.get("col_contrast_mean"),
                "n_images": images.get("n_images", len(images["palettes"])),
                "max_images": images.get("max_color_images")}

    def resolve(self, model_id: str | None) -> str:
        """Prašomas modelis, jei jo svoriai įkelti, kitaip — pagrindinis."""
        return model_id if model_id in self.predictors else "nn_main"

    def predict(self, items: list[dict], images: list | None = None, model_id: str = "nn_main") -> list[dict]:
        with self.lock:
            return self.predictors[self.resolve(model_id)].predict(items, images)

    def explain(self, item: dict, images=None, model_id: str = "nn_main") -> dict:
        """Kaip keičiasi prognozė: kiekvienos `features` žymos indėlis (pašalinus ją) ir ploto kreivė."""
        tags = [t for t in (item.get("features") or []) if t]
        variants = [item]
        for t in tags:
            variants.append({**item, "features": [x for x in tags if x != t]})
        base_area = _num(item.get("indoor"))
        factors = [0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0]
        if base_area:
            for f in factors:
                variants.append({**item, "indoor": round(base_area * f, 1)})
        imgs = [images] * len(variants) if images is not None else None
        out = self.predict(variants, imgs, model_id)
        base = out[0]["price"]
        contrib = [{"tag": t, "delta": int(base - out[1 + i]["price"]),
                    "delta_pct": round(100 * (base / out[1 + i]["price"] - 1), 2)} for i, t in enumerate(tags)]
        contrib.sort(key=lambda c: -abs(c["delta"]))
        curve = []
        if base_area:
            off = 1 + len(tags)
            curve = [{"indoor": round(base_area * f, 1), "price": out[off + i]["price"]} for i, f in enumerate(factors)]
        return {"price": base, "tags": contrib, "area_curve": curve}

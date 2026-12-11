"""
Spalvų požymiai iš nuotraukų (K-means iš KNN kursinio, K=5, savas įgyvendinimas).

Kiekvienai nuotraukai: 100x100 → K-means (K=5) RGB pikseliams → centrai į HSV →
klasterių dalys sumuojamos į FIKSUOTUS atspalvių / šviesumo intervalus.
Objektui: vidurkis ir maksimumas per jo nuotraukas.

Atnaujinamas (resumable): apdoroja kiek spėja per --budget sekundžių ir saugo progresą.
    python models/img_colors.py               # (--budget 160 — riboti laiką ir tęsti vėliau)
"""
from __future__ import annotations
import argparse, colorsys, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, N_JOBS
from images_index import load_index

K, THUMB, MAX_ITER, TOL = 5, 100, 40, 0.5
MAX_IMGS = 8          # max nuotraukų objektui (kaip CLIP)
OUT = PROC / "colors_partial.jsonl"


def kmeans_rgb(X: np.ndarray, k: int = K, seed: int = 0):
    """K-means su k-means++ inicializacija (numpy tik masyvams)."""
    rng = np.random.default_rng(seed)
    X = X.astype(np.float32)
    c = [X[rng.integers(len(X))]]
    d2 = ((X - c[0]) ** 2).sum(1)
    for _ in range(1, k):
        p = d2 / d2.sum() if d2.sum() > 0 else None
        c.append(X[rng.choice(len(X), p=p)])
        d2 = np.minimum(d2, ((X - c[-1]) ** 2).sum(1))
    C = np.array(c)
    for _ in range(MAX_ITER):
        D = (X * X).sum(1)[:, None] + (C * C).sum(1)[None] - 2 * X @ C.T
        lab = D.argmin(1)
        newC = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
        shift = np.abs(newC - C).max()
        C = newC
        if shift < TOL:
            break
    D = (X * X).sum(1)[:, None] + (C * C).sum(1)[None] - 2 * X @ C.T
    lab = D.argmin(1)
    frac = np.bincount(lab, minlength=k) / len(lab)
    return C, frac


def color_group(r: float, g: float, b: float) -> str | None:
    """K-means centras (RGB 0..1) → fiksuota spalvų grupė (None — nepriskirta, pvz. geltona / violetinė)."""
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hd = h * 360
    if v < 0.25:
        return "dark"
    if s < 0.15 and v > 0.8:
        return "white"
    if s < 0.15:
        return "gray"
    if 170 <= hd <= 250:
        return "blue"           # baseinas, jūra, dangus
    if 70 <= hd < 170:
        return "green"          # sodas, augmenija
    if hd < 50 or hd >= 330:
        return "warm"           # medis, terakota, smėlis
    return None


def palette_details(path: str) -> dict | None:
    """Vienos nuotraukos paletė: 5 K-means centrai (hex + dalis + grupė) ir modelio požymiai (`features`)."""
    try:
        img = Image.open(path).convert("RGB").resize((THUMB, THUMB))
    except Exception:
        return None
    px = np.asarray(img).reshape(-1, 3)
    C, frac = kmeans_rgb(px, seed=len(path))
    f = dict(blue=0.0, green=0.0, white=0.0, dark=0.0, warm=0.0, gray=0.0)
    swatches = []
    for (r, g, b), w in zip(C / 255.0, frac):
        grp = color_group(r, g, b)
        if grp:
            f[grp] += w
        rgb = np.clip(np.rint(np.array([r, g, b]) * 255), 0, 255).astype(int)
        swatches.append({"hex": "#{:02x}{:02x}{:02x}".format(*rgb), "share": float(w), "group": grp})
    hsv = np.asarray(img.convert("HSV")).reshape(-1, 3) / 255.0
    f["brightness"] = float(hsv[:, 2].mean())
    f["saturation"] = float(hsv[:, 1].mean())
    f["contrast"] = float(hsv[:, 2].std())
    swatches.sort(key=lambda x: -x["share"])
    return {"features": f, "swatches": swatches}


def palette_features(path: str) -> dict | None:
    d = palette_details(path)
    return d["features"] if d else None


def process_property(item):
    ref, paths = item
    feats = [x for x in (palette_features(p) for p in paths[:MAX_IMGS]) if x]
    if not feats:
        return {"reference": ref}
    keys = feats[0].keys()
    out = {"reference": ref}
    for k in keys:
        v = np.array([f[k] for f in feats])
        out[f"col_{k}_mean"] = float(v.mean())
        out[f"col_{k}_max"] = float(v.max())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=1e9)
    ap.add_argument("--workers", type=int, default=N_JOBS)
    a = ap.parse_args()
    t0 = time.time()
    idx = load_index()
    done = set()
    if OUT.exists():
        done = {json.loads(l)["reference"] for l in OUT.open(encoding="utf-8")}
    todo = [(r, p) for r, p in idx.items() if r not in done]
    print(f"liko {len(todo)} / {len(idx)}")
    n = 0
    with ProcessPoolExecutor(a.workers) as ex, OUT.open("a", encoding="utf-8") as fo:
        batch = a.workers * 8
        for i in range(0, len(todo), batch):
            for res in ex.map(process_property, todo[i:i + batch]):
                fo.write(json.dumps(res) + "\n")
                n += 1
            fo.flush()
            if time.time() - t0 > a.budget:
                break
    print(f"apdorota {n}, liko {len(todo) - n}")
    if len(todo) - n == 0:
        import pandas as pd
        df = pd.read_json(OUT, lines=True).drop_duplicates("reference")
        df.to_parquet(PROC / "colors.parquet")
        print("DONE ->", PROC / "colors.parquet", df.shape)


if __name__ == "__main__":
    main()

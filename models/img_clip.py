"""
CLIP (ViT-B/32, ONNX) požymiai iš nuotraukų.

1) Kiekvienos nuotraukos 512-d embedding'as (normalizuotas).
2) Objektui: embedding'ų vidurkis (vėliau PCA treniravime) +
   zero-shot balai su tekstinėmis užklausomis (max ir mean per nuotraukas).

Atnaujinamas: apdoroja kiek spėja per --budget s, progresas data/processed/clip_parts/.
    python models/img_clip.py                 # visos nuotraukos (be laiko ribos)
    python models/img_clip.py --budget 160    # tik 160 s, tada tęsti kitu paleidimu
    python models/img_clip.py --finalize      # sujungia ir paskaičiuoja zero-shot balus
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, CLIP_DIR, N_JOBS, USE_GPU
from images_index import load_index

BASE_IMGS = 8                                   # pirmo paleidimo nuotraukų skaičius
MAX_IMGS = int(os.environ.get("MAX_IMGS", 16))   # nuotraukų objektui (su GPU galima daugiau)
PARTS = PROC / "clip_parts"
PARTS.mkdir(parents=True, exist_ok=True)
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

# (pavadinimas, teigiama užklausa, neigiama užklausa arba None)
PROMPTS = {
    "pool":        "a photo of a private swimming pool",
    "sea_view":    "a photo of a sea view from a terrace or balcony",
    "garden":      "a photo of a large green garden",
    "modern_kitchen": "a photo of a modern renovated kitchen",
    "old_kitchen": "a photo of an old outdated kitchen",
    "luxury_living": "a photo of a luxury living room",
    "old_interior": "a photo of an old outdated interior that needs renovation",
    "luxury_villa": "a photo of a modern luxury villa exterior",
    "apartment_block": "a photo of an apartment building facade",
    "country_house": "a photo of a rural country house in the countryside",
    "marble_bath": "a photo of a luxury bathroom with marble",
    "small_room":  "a photo of a small cramped room",
    "empty_room":  "a photo of an empty unfurnished room",
    "plot_land":   "a photo of an empty plot of land or construction site",
    "golf":        "a photo of a golf course",
    "mountain_view": "a photo of a mountain view",
    "terrace":     "a photo of a large terrace",
    "bedroom":     "a photo of a bedroom",
    "kitchen":     "a photo of a kitchen",
    "bathroom":    "a photo of a bathroom",
    "exterior":    "a photo of the exterior of a house",
    "living":      "a photo of a living room",
    "floor_plan":  "a floor plan drawing of an apartment",
    "aerial":      "an aerial drone view of a property",
    "street":      "a photo of a street in a town",
    "pool_area":   "a photo of a pool area with sun loungers",
    "beach":       "a photo of a sandy beach and the sea",
    "dining":      "a photo of a dining room",
}

# kambario / nuotraukos tipas (kiekviena nuotrauka priskiriama vienam pagal didžiausią panašumą)
ROOM_KEYS = ["exterior", "living", "kitchen", "bedroom", "bathroom", "pool_area", "sea_view", "floor_plan",
             "aerial", "street", "dining", "plot_land", "garden", "terrace"]
# kokybės skirtumai (teigiama − neigiama užklausa) skaičiuojami tik atitinkamo tipo nuotraukose
QUALITY = {
    "kitchen": ("modern_kitchen", "old_kitchen"),
    "living": ("luxury_living", "old_interior"),
    "bathroom": ("marble_bath", "old_interior"),
    "exterior": ("luxury_villa", "apartment_block"),
}


def preprocess(path: str) -> np.ndarray | None:
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        return None
    w, h = im.size
    s = 224 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size
    l, t = (w - 224) // 2, (h - 224) // 2
    im = im.crop((l, t, l + 224, t + 224))
    a = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return a.transpose(2, 0, 1)


def session(name):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = N_JOBS
    prov = ["CPUExecutionProvider"]
    if USE_GPU and "CUDAExecutionProvider" in ort.get_available_providers():
        prov = ["CUDAExecutionProvider"] + prov
    return ort.InferenceSession(str(CLIP_DIR / name), o, providers=prov)


def embed_images(budget: float):
    """Apskaičiuoja trūkstamus embedding'us. Jei MAX_IMGS padidintas, esami failai papildomi."""
    t0 = time.time()
    idx = load_index()
    refs = sorted(idx)
    have = {f.stem for f in PARTS.glob("*.npz")}
    log = PROC / f"clip_done_{MAX_IMGS}.txt"            # objektai, papildyti iki MAX_IMGS
    done = set(log.read_text().split()) if log.exists() else set()
    todo = []
    for r in refs:
        need = min(MAX_IMGS, len(idx[r]))
        if r not in have:
            todo.append((r, 0))
        elif need > BASE_IMGS and r not in done:
            todo.append((r, BASE_IMGS))                 # pirmos BASE_IMGS jau apskaičiuotos
    print(f"liko {len(todo)} / {len(refs)} (MAX_IMGS={MAX_IMGS})")
    sess = session("clip_vision.onnx")
    n_done = 0
    for ref, start in todo:
        paths = idx[ref][start:MAX_IMGS]
        arrs = [a for a in (preprocess(p) for p in paths) if a is not None]
        old = np.load(PARTS / f"{ref}.npz")["emb"] if start else np.zeros((0, 512), np.float16)
        if arrs:
            emb = sess.run(None, {"pixel_values": np.stack(arrs)})[0]
            emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float16)
            emb = np.concatenate([old, emb])
        else:
            emb = old
        np.savez_compressed(PARTS / f"{ref}.npz", emb=emb)
        with log.open("a") as fo:
            fo.write(ref + "\n")
        n_done += 1
        if time.time() - t0 > budget:
            break
    print(f"apdorota {n_done}, liko {len(todo) - n_done}, {n_done / (time.time() - t0):.2f} obj/s")


def text_embeddings() -> np.ndarray:
    from simple_tokenizer import SimpleTokenizer          # OpenAI CLIP BPE tokenizeris
    tok = SimpleTokenizer(str(CLIP_DIR / "bpe_simple_vocab_16e6.txt.gz"))
    sot, eot = tok.encoder["<|startoftext|>"], tok.encoder["<|endoftext|>"]
    sess = session("clip_text.onnx")
    names = [i.name for i in sess.get_inputs()]
    enc = [[sot] + tok.encode(t) + [eot] for t in PROMPTS.values()]
    L = 77
    ids = np.zeros((len(enc), L), np.int64)
    att = np.zeros((len(enc), L), np.int64)
    for i, e in enumerate(enc):
        x = e[:L]
        ids[i, :len(x)] = x
        att[i, :len(x)] = 1
    feed = {"input_ids": ids}
    if "attention_mask" in names:
        feed["attention_mask"] = att
    out = sess.run(["text_embeds"], feed)[0]
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def property_scores(emb: np.ndarray, T: np.ndarray) -> tuple[dict, np.ndarray]:
    """Vieno objekto nuotraukų (n_img, 512) embedding'ai → zero-shot balai, kambarių tipai, kokybė + vidurkis.
    Naudojama ir mokyme (finalize), ir prognozėje (predict.py)."""
    keys = list(PROMPTS)
    emb = np.asarray(emb, np.float32)
    r = {"n_images": len(emb)}
    if not len(emb):
        return r, np.full(512, np.nan, np.float32)
    sim = 100 * emb @ T.T                          # (n_img, P)
    for j, k in enumerate(keys):
        r[f"clip_{k}_max"] = float(sim[:, j].max())
        r[f"clip_{k}_mean"] = float(sim[:, j].mean())
    # nuotraukų tipai ir jų dalys
    room = np.array(ROOM_KEYS)[sim[:, [keys.index(k) for k in ROOM_KEYS]].argmax(1)]
    for k in ROOM_KEYS:
        r[f"room_frac_{k}"] = float((room == k).mean())
    # kokybė tik tinkamo tipo nuotraukose
    for k, (pos, neg) in QUALITY.items():
        msk = room == k
        d = sim[:, keys.index(pos)] - sim[:, keys.index(neg)]
        r[f"room_q_{k}"] = float(d[msk].mean()) if msk.any() else np.nan
    lux = sim[:, [keys.index(k) for k in ("luxury_villa", "luxury_living", "marble_bath", "modern_kitchen")]].mean(1)
    old = sim[:, [keys.index(k) for k in ("old_interior", "old_kitchen", "small_room", "empty_room")]].mean(1)
    r["room_quality_index"] = float((lux - old).mean())
    r["room_quality_top3"] = float(np.sort(lux - old)[-3:].mean())
    return r, emb.mean(0)


def embed_paths(paths, sess=None) -> np.ndarray:
    """Nuotraukų failai → normalizuoti CLIP embedding'ai (n, 512), float16 kaip mokyme. Naudoja predict.py."""
    sess = sess or session("clip_vision.onnx")
    arrs = [a for a in (preprocess(p) for p in paths[:MAX_IMGS]) if a is not None]
    if not arrs:
        return np.zeros((0, 512), np.float16)
    emb = sess.run(None, {"pixel_values": np.stack(arrs)})[0]
    return (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float16)


def finalize():
    import pandas as pd
    T = text_embeddings()                       # (P, 512)
    np.save(PROC / "clip_prompt_emb.npy", T)    # užklausų embedding'ai (prognozei nereikia teksto modelio)
    rows, means = [], []
    for f in sorted(PARTS.glob("*.npz")):
        r, m = property_scores(np.load(f)["emb"], T)
        rows.append({"reference": f.stem, **r})
        means.append(m)
    df = pd.DataFrame(rows)
    df.to_parquet(PROC / "clip_scores.parquet")
    np.save(PROC / "clip_mean_emb.npy", np.stack(means))
    pd.Series(df["reference"]).to_csv(PROC / "clip_mean_emb_refs.csv", index=False)
    print("DONE", df.shape)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=1e9)
    ap.add_argument("--finalize", action="store_true")
    a = ap.parse_args()
    finalize() if a.finalize else embed_images(a.budget)

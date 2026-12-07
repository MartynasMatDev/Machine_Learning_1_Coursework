"""
CLIP (ViT-B/32, ONNX) požymiai iš nuotraukų.

1) Kiekvienos nuotraukos 512-d embedding'as (normalizuotas).
2) Objektui: embedding'ų vidurkis (vėliau PCA treniravime) +
   zero-shot balai su tekstinėmis užklausomis (max ir mean per nuotraukas).

Atnaujinamas: apdoroja kiek spėja per --budget s, progresas data/processed/clip_parts/.
    python src/img_clip.py                 # visos nuotraukos (be laiko ribos)
    python src/img_clip.py --budget 160    # tik 160 s, tada tęsti kitu paleidimu
    python src/img_clip.py --finalize      # sujungia ir paskaičiuoja zero-shot balus
"""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import PROC, MODELS, N_JOBS, USE_GPU
from images_index import load_index

MAX_IMGS = int(os.environ.get("MAX_IMGS", 8))   # nuotraukų objektui (su GPU galima daugiau)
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
    return ort.InferenceSession(str(MODELS / name), o, providers=prov)


def embed_images(budget: float):
    t0 = time.time()
    idx = load_index()
    refs = sorted(idx)
    done = {p.stem for p in PARTS.glob("*.npz")}
    todo = [r for r in refs if r not in done]
    print(f"liko {len(todo)} / {len(refs)}")
    sess = session("clip_vision.onnx")
    n = 0
    for ref in todo:
        arrs = [a for a in (preprocess(p) for p in idx[ref][:MAX_IMGS]) if a is not None]
        if arrs:
            emb = sess.run(None, {"pixel_values": np.stack(arrs)})[0]
            emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        else:
            emb = np.zeros((0, 512), np.float32)
        np.savez_compressed(PARTS / f"{ref}.npz", emb=emb.astype(np.float16))
        n += 1
        if time.time() - t0 > budget:
            break
    print(f"apdorota {n}, liko {len(todo) - n}, {n / (time.time() - t0):.2f} obj/s")


def text_embeddings() -> np.ndarray:
    from simple_tokenizer import SimpleTokenizer          # OpenAI CLIP BPE tokenizeris
    tok = SimpleTokenizer(str(MODELS / "bpe_simple_vocab_16e6.txt.gz"))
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


def finalize():
    import pandas as pd
    T = text_embeddings()                       # (P, 512)
    keys = list(PROMPTS)
    rows, means = [], []
    for f in sorted(PARTS.glob("*.npz")):
        emb = np.load(f)["emb"].astype(np.float32)
        r = {"reference": f.stem, "n_images": len(emb)}
        if len(emb):
            sim = 100 * emb @ T.T                  # (n_img, P)
            for j, k in enumerate(keys):
                r[f"clip_{k}_max"] = float(sim[:, j].max())
                r[f"clip_{k}_mean"] = float(sim[:, j].mean())
            m = emb.mean(0)
        else:
            m = np.full(512, np.nan, np.float32)
        rows.append(r)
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

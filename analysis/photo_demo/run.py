"""
Svetainės nuotraukų animacijos duomenys: tikra objekto nuotrauka perleidžiama per pipeline kodą
(img_clip.preprocess / embed_paths, CLIP užklausos, kambario tipas, img_colors K-means).

    python analysis/photo_demo/run.py . kelias/iki/nuotraukos.jpg

Rezultatas: frontend/public/demo/*.png|jpg ir frontend/src/lib/photoDemo.json. Reikia models/clip/clip_vision.onnx.
"""
import sys, json, colorsys
import numpy as np
from PIL import Image
ROOT = sys.argv[1]; SRC = sys.argv[2]; OUT = ROOT + "/frontend/public/demo"
sys.path.insert(0, ROOT + "/models")
import joblib
from img_clip import preprocess, embed_paths, property_scores, PROMPTS, ROOM_KEYS, QUALITY, MEAN, STD
from img_colors import kmeans_rgb, palette_features, THUMB

im = Image.open(SRC).convert("RGB")
jpg = SRC                                               # skaičiuojama iš originalo
web = im.copy(); web.thumbnail((1280, 1280)); web.save(OUT + "/photo.jpg", quality=84)   # rodymui svetainėje
W, H = im.size
s = 224 / min(W, H); rw, rh = max(224, round(W * s)), max(224, round(H * s))
l, t = (rw - 224) // 2, (rh - 224) // 2
crop = im.resize((rw, rh), Image.BICUBIC).crop((l, t, l + 224, t + 224)); crop.save(OUT + "/photo_224.png")
a = preprocess(jpg)                                    # (3, 224, 224) — tas pats kodas kaip mokyme
raw = np.asarray(crop, np.float32) / 255.0
def cmap(x):                                          # -2.5..2.5 → mėlyna–balta–raudona
    x = np.clip(x / 2.5, -1, 1)[..., None]
    neg = np.array([15, 98, 254]) / 255; pos = np.array([218, 30, 40]) / 255; w = np.ones(3)
    c = np.where(x < 0, w + (neg - w) * -x, w + (pos - w) * x)
    return Image.fromarray((c * 255).astype(np.uint8))
for i, ch in enumerate("rgb"):
    cmap(a[i]).save(OUT + f"/photo_{ch}.png")
emb = embed_paths([jpg]).astype(np.float32)            # (1, 512), L2 normalizuotas
T = joblib.load(ROOT + "/models/main/state.joblib")["prompt_emb"]
keys = list(PROMPTS)
sim = (100 * emb @ T.T)[0]
props, _ = property_scores(emb, T)
room_sims = {k: float(sim[keys.index(k)]) for k in ROOM_KEYS}
room = max(room_sims, key=room_sims.get)
thumb = Image.open(jpg).convert("RGB").resize((THUMB, THUMB)); thumb.save(OUT + "/photo_100.png")
C, frac = kmeans_rgb(np.asarray(thumb).reshape(-1, 3), seed=len(jpg))
pal = []
for (r, g, b), w in sorted(zip(C / 255.0, frac), key=lambda z: -z[1]):
    h, s_, v = colorsys.rgb_to_hsv(r, g, b); hd = h * 360
    cat = ("dark" if v < .25 else "white" if s_ < .15 and v > .8 else "gray" if s_ < .15 else
           "blue" if 170 <= hd <= 250 else "green" if 70 <= hd < 170 else "warm" if hd < 50 or hd >= 330 else "kita")
    pal.append({"hex": "#%02x%02x%02x" % tuple(int(x * 255) for x in (r, g, b)), "frac": round(float(w), 3),
                "h": round(hd), "s": round(s_, 2), "v": round(v, 2), "cat": cat})
colors = {k: round(float(v), 3) for k, v in palette_features(jpg).items()}
out = {
  "size": [W, H], "resized": [rw, rh], "crop": [l, t],
  "channel": [{"ch": c, "raw_mean": round(float(raw[..., i].mean()), 3), "mean": float(MEAN[i]), "std": float(STD[i]),
               "norm_mean": round(float(a[i].mean()), 3), "norm_min": round(float(a[i].min()), 2), "norm_max": round(float(a[i].max()), 2)} for i, c in enumerate("RGB")],
  "emb": [round(float(x), 4) for x in emb[0]],
  "sims": sorted([{"key": k, "prompt": PROMPTS[k], "sim": round(float(sim[j]), 2)} for j, k in enumerate(keys)], key=lambda d: -d["sim"]),
  "room": room, "room_sims": sorted([{"key": k, "sim": round(v, 2)} for k, v in room_sims.items()], key=lambda d: -d["sim"]),
  "quality_index": round(props["room_quality_index"], 2),
  "palette": pal, "colors": colors,
  "n_clip_feats": sum(1 for k in props if k.startswith("clip_")), "n_room_feats": sum(1 for k in props if k.startswith("room_")),
}
json.dump(out, open(ROOT + "/frontend/src/lib/photoDemo.json", "w"), ensure_ascii=False, default=lambda x: round(float(x), 4))
print("room", room, "top", [(d["key"], d["sim"]) for d in out["sims"][:8]])
print("palette", pal); print("colors", colors); print("chan", out["channel"])

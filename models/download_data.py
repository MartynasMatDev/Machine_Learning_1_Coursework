"""
Parsisiunčia duomenų rinkinį (Zenodo) ir CLIP modelį (HuggingFace + OpenAI tokenizerio žodynas).
Jau esami failai praleidžiami.
    python models/download_data.py            # viskas (~3,3 GB)
    python models/download_data.py --no-images  # tik lentelė ir aprašymai (~11 MB)
    python models/download_data.py --clip       # tik CLIP vaizdo modelis prognozei su nuotraukomis (~350 MB)
"""
from __future__ import annotations
import argparse, os, sys, urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAW_DIR, CLIP_DIR

Z = "https://zenodo.org/records/10962212/files/{}?download=1"
FILES = {
    RAW_DIR / "properties.csv": Z.format("properties.csv"),
    RAW_DIR / "descriptions.tar.gz": Z.format("descriptions.tar.gz"),
    RAW_DIR / "readme.txt": Z.format("readme.txt"),
    RAW_DIR / "images.tar.gz": Z.format("images.tar.gz"),
    CLIP_DIR / "clip_vision.onnx": "https://huggingface.co/Qdrant/clip-ViT-B-32-vision/resolve/main/model.onnx",
    CLIP_DIR / "clip_text.onnx": "https://huggingface.co/Qdrant/clip-ViT-B-32-text/resolve/main/model.onnx",
    CLIP_DIR / "bpe_simple_vocab_16e6.txt.gz":
        "https://raw.githubusercontent.com/openai/CLIP/main/clip/bpe_simple_vocab_16e6.txt.gz",
}


def fetch(url: str, dest: Path):
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {dest.name}: {done / total:6.1%} ({done >> 20} / {total >> 20} MB)", end="")
    tmp.replace(dest)
    print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-images", action="store_true",
                    help="tik lentelė ir aprašymai: be images.tar.gz (2,7 GB) ir CLIP modelių")
    ap.add_argument("--clip", action="store_true",
                    help="tik tai, ko reikia prognozei su naujomis nuotraukomis: clip_vision.onnx + BPE žodynas")
    a = ap.parse_args()
    for dest, url in FILES.items():
        if a.clip and dest.name not in ("clip_vision.onnx", "bpe_simple_vocab_16e6.txt.gz"):
            continue
        if a.no_images and (dest.name == "images.tar.gz" or dest.parent == CLIP_DIR):
            continue
        if dest.exists() and dest.stat().st_size > 0:
            print("yra:", dest.name)
            continue
        print("siunčiama:", dest.name)
        fetch(url, dest)

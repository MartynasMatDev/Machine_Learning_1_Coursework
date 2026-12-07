"""Išpakuoja archyvus (jei reikia) ir sudaro {reference: [nuotraukų keliai]} indeksą."""
from __future__ import annotations
import json, os, sys, tarfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import RAW, RAW_DIR, PROC, IMG_ROOT

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}
INDEX = PROC / "images_index.json"


def extract(name: str, budget_files: int | None = None) -> bool:
    """Išpakuoja tar.gz į data/raw. Grąžina True, kai baigta."""
    src = RAW / name
    marker = RAW_DIR / f".{name}.done"
    if marker.exists():
        return True
    if not src.exists():
        raise FileNotFoundError(src)
    with tarfile.open(src, "r:gz") as tf:
        for m in tf:
            if not (m.isfile() or m.isdir()):
                continue
            dest = RAW_DIR / m.name
            if m.isfile() and dest.exists() and dest.stat().st_size == m.size:
                continue
            tf.extract(m, RAW_DIR, filter="data") if sys.version_info >= (3, 12) else tf.extract(m, RAW_DIR)
    marker.touch()
    return True


def build_index() -> dict:
    roots = [p for p in IMG_ROOT.iterdir() if p.is_dir()]
    idx: dict[str, list[str]] = {}
    for d in roots:
        imgs = sorted(str(f) for f in d.iterdir() if f.suffix.lower() in IMG_EXT)
        if imgs:
            idx[d.name] = imgs
    INDEX.write_text(json.dumps(idx))
    return idx


def load_index() -> dict:
    if INDEX.exists():
        idx = json.loads(INDEX.read_text())
        first = next(iter(idx.values()), [None])[0]
        if first and Path(first).exists():       # indeksas iš kito kompiuterio — perkurti
            return idx
    return build_index()


if __name__ == "__main__":
    if not (IMG_ROOT.exists() and any(IMG_ROOT.iterdir())):
        print("išpakuojama images.tar.gz → data/raw/ (gali užtrukti kelias minutes)...")
        extract("images.tar.gz")
    idx = build_index()
    print("objektų su nuotraukomis:", len(idx), "nuotraukų:", sum(map(len, idx.values())))

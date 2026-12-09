"""Bendri projekto nustatymai."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"          # properties.csv, descriptions.tar.gz, images.tar.gz, readme.txt
RAW = RAW_DIR
PROC = DATA / "processed"       # kešai (parquet / npy)
MODELS = ROOT / "models"
CLIP_DIR = MODELS / "clip"        # CLIP ONNX modeliai + BPE žodynas
MAIN = MODELS / "main"            # pagrindinis modelis: tinklo svoriai + būsena prognozei
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"

for p in (DATA, RAW_DIR, PROC, MODELS, CLIP_DIR, MAIN, REPORTS, FIG):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
N_JOBS = int(os.environ.get("N_JOBS", os.cpu_count() or 4))     # gijų skaičius
USE_GPU = os.environ.get("USE_GPU", "0") == "1"                # tinklo mokymas (CUDA) ir CLIP ant GPU
N_FOLDS = 5
TEST_FRAC = 0.15

# Išpakuotų nuotraukų aplankas (images/<reference>/*.jpg). Pagal nutylėjimą data/raw/images,
# galima nurodyti kitą per aplinkos kintamąjį IMG_ROOT.
IMG_ROOT = Path(os.environ.get("IMG_ROOT", str(RAW_DIR / "images")))

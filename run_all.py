"""
Visas pipeline vienu paleidimu. Jau atlikti žingsniai (išsaugoti kešai) praleidžiami.

    python run_all.py                  # nuo nulio arba tęsti
    python run_all.py --skip-images    # naudoti repozitorijoje esančius nuotraukų požymius
    python run_all.py --only-train     # tik neuroninio tinklo mokymas + analizė
    python run_all.py --no-cv          # be 5-fold CV (tik galutinis modelis ir test įvertinimas)

GPU: nustatykite USE_GPU=1 (Windows: set USE_GPU=1, Linux/macOS: export USE_GPU=1).
Rezultatas: models/main/ (tinklo svoriai + būsena prognozei), reports/results.csv, analysis/*.md.
"""
import argparse, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"
COMPARE = ["nn_main", "nn_be_nuotrauku"]      # pagrindinis modelis + palyginimas be nuotraukų


def py(*args):
    cmd = [sys.executable, *map(str, args)]
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-images", action="store_true")
    ap.add_argument("--only-train", action="store_true")
    ap.add_argument("--no-cv", action="store_true")
    a = ap.parse_args()

    if not a.only_train:
        py("models/download_data.py", *(["--no-images"] if a.skip_images else []))   # trūkstami failai
        if not (PROC / "base.parquet").exists() or not (PROC / "feature_tags.json").exists():
            py("models/prepare.py")
        if not a.skip_images:
            if not (PROC / "clip_scores.parquet").exists() or not (PROC / "colors.parquet").exists():
                py("models/images_index.py")
            if not (PROC / "clip_scores.parquet").exists() or not (PROC / "clip_prompt_emb.npy").exists():
                py("models/img_clip.py")
                py("models/img_clip.py", "--finalize")
            if not (PROC / "colors.parquet").exists():
                py("models/img_colors.py")

    py("models/nn.py", "--final", "--exp", *COMPARE)       # → models/main/ + test įvertinimas
    if not a.no_cv:
        py("models/nn.py", "--exp", *COMPARE)              # 5-fold CV
    py("analysis/eda.py")                                  # duomenų analizė → analysis/EDA.md
    py("analysis/results_analysis.py")                     # rezultatai → analysis/RESULTS.md
    print("\nModelis: models/main/   Prognozė: python models/predict.py --json objektas.json")

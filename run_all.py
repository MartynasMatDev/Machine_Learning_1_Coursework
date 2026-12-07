"""
Visas pipeline vienu paleidimu. Jau atlikti žingsniai (išsaugoti kešai) praleidžiami.

    python run_all.py                  # nuo nulio arba tęsti
    python run_all.py --skip-images    # naudoti repozitorijoje esančius nuotraukų požymius
    python run_all.py --only-train     # tik eksperimentai + ansamblis

GPU: nustatykite USE_GPU=1 (Windows: set USE_GPU=1, Linux/macOS: export USE_GPU=1).
"""
import argparse, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROC = ROOT / "data" / "processed"

CV_EXPS = ["naive_ppm2", "ridge_tab", "rf_tab", "knn_reg", "lgb_basic", "lgb_feat", "lgb_loc", "lgb_text",
           "lgb_knn", "lgb_colors", "lgb_clip", "lgb_full", "cat_full", "xgb_full", "mlp_full"]
FINAL_EXPS = ["rf_tab", "knn_reg", "lgb_full", "cat_full", "xgb_full"]
ENSEMBLE = ["lgb_full", "cat_full", "xgb_full", "knn_reg"]


def py(*args):
    cmd = [sys.executable, *map(str, args)]
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-images", action="store_true")
    ap.add_argument("--only-train", action="store_true")
    a = ap.parse_args()

    if not a.only_train:
        py("src/download_data.py", *(["--no-images"] if a.skip_images else []))   # trūkstami failai
        if not (PROC / "base.parquet").exists():
            py("src/prepare.py")
        if not a.skip_images:
            if not (PROC / "clip_scores.parquet").exists() or not (PROC / "colors.parquet").exists():
                py("src/images_index.py")
            if not (PROC / "clip_scores.parquet").exists():
                py("src/img_clip.py")
                py("src/img_clip.py", "--finalize")
            if not (PROC / "colors.parquet").exists():
                py("src/img_colors.py")

    py("src/train.py", "--exp", *CV_EXPS)
    py("src/train.py", "--final", "--exp", *FINAL_EXPS)
    py("src/ensemble.py", *ENSEMBLE)
    print("\nRezultatai: reports/results.csv, reports/ensemble.json")

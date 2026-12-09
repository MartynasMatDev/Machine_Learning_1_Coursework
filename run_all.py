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

CV_EXPS = ["naive_ppm2", "ridge_tab", "rf_tab", "knn_reg",
           # ablacija: kiekvienas žingsnis prideda po požymių grupę
           "lgb_basic", "lgb_feat", "lgb_loc", "lgb_text", "lgb_tfidf", "lgb_geo", "lgb_knn", "lgb_colors",
           "lgb_clip", "lgb_full", "lgb_clean", "lgb_sel",
           # mokymo variantai ir kiti modeliai
           "lgb_tuned", "lgb_q", "lgb_seeds", "lgb_sel_q", "cat_full", "cat_sel", "cat_q", "xgb_full", "mlp_full"]
FINAL_EXPS = ["rf_tab", "knn_reg", "lgb_full", "lgb_sel", "lgb_q", "lgb_seeds", "lgb_sel_q",
              "cat_full", "cat_sel", "cat_q", "xgb_full"]
NN_EXPS = ["nn_mlp", "nn_huber", "nn_img", "nn_multi"]             # models/nn.py (reikia torch)
ENSEMBLE_TREES = ["lgb_seeds", "lgb_q", "cat_sel", "cat_full", "cat_q", "xgb_full", "knn_reg"]
ENSEMBLE = ["lgb_seeds", "lgb_q", "cat_sel", "cat_full", "xgb_full", "knn_reg"] + NN_EXPS


def py(*args):
    cmd = [sys.executable, *map(str, args)]
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-images", action="store_true")
    ap.add_argument("--only-train", action="store_true")
    ap.add_argument("--tune", action="store_true", help="prieš treniravimą paleisti Optuna (models/tune.py)")
    a = ap.parse_args()

    if not a.only_train:
        py("models/download_data.py", *(["--no-images"] if a.skip_images else []))   # trūkstami failai
        if not (PROC / "base.parquet").exists():
            py("models/prepare.py")
        if not a.skip_images:
            if not (PROC / "clip_scores.parquet").exists() or not (PROC / "colors.parquet").exists():
                py("models/images_index.py")
            if not (PROC / "clip_scores.parquet").exists():
                py("models/img_clip.py")
                py("models/img_clip.py", "--finalize")
            if not (PROC / "colors.parquet").exists():
                py("models/img_colors.py")

    if a.tune or not (ROOT / "reports" / "best_params_lgb.json").exists():
        py("models/tune.py", "--trials", "30")
    py("models/train.py", "--exp", *CV_EXPS)
    py("models/train.py", "--final", "--exp", *FINAL_EXPS)
    try:
        import torch  # noqa: F401
        have_torch = True
    except ImportError:
        have_torch = False
        print("\n[!] torch neįdiegtas — neuroniniai tinklai praleidžiami (pip install torch)")
    if have_torch:
        py("models/nn.py", "--exp", *NN_EXPS)
        py("models/nn.py", "--final", "--exp", *NN_EXPS)
    py("models/ensemble.py", *(ENSEMBLE if have_torch else ENSEMBLE_TREES))
    py("analysis/eda.py")                       # duomenų analizės grafikai → analysis/EDA.md
    py("analysis/results_analysis.py")          # rezultatų grafikai → analysis/RESULTS.md
    print("\nRezultatai: reports/results.csv, reports/ensemble.json, analysis/EDA.md, analysis/RESULTS.md")

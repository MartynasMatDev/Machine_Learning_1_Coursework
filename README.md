# NT kainos prognozavimas — Real Estate Southern Spain 2024

P176B104 Mašininio mokymo algoritmai, 1 inžinerinis projektas.
Objekto kainos prognozė iš lentelės požymių, aprašymo teksto ir nuotraukų (CLIP + K-means spalvos).

## Greitas startas

```bash
git clone <repo-url> && cd <repo>
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python run_all.py --skip-images        # naudoja repozitorijoje esančius nuotraukų požymius (~5–10 min)
# arba
python run_all.py                      # viskas nuo nulio, įskaitant 2,7 GB nuotraukų apdorojimą
```

Repozitorijoje jau yra duomenų rinkinio lentelė ir aprašymai (`data/raw/`) bei apskaičiuoti
nuotraukų požymiai (`data/processed/`), todėl modeliams treniruoti **nieko parsisiųsti nereikia**.
Nuotraukos (`images.tar.gz`, 2,7 GB) ir CLIP ONNX modeliai į GitHub netelpa (failo limitas 100 MB) —
jų reikia tik norint perskaičiuoti nuotraukų požymius; `run_all.py` juos parsisiunčia automatiškai.

### Galingesnei įrangai

| Kintamasis | Reikšmė | Ką daro |
|---|---|---|
| `N_JOBS` | pvz. `16` | gijų skaičius (pagal nutylėjimą — visi branduoliai) |
| `USE_GPU` | `1` | CatBoost / XGBoost ant GPU, CLIP per `onnxruntime-gpu` |
| `MAX_IMGS` | pvz. `24` | kiek nuotraukų objektui naudoja CLIP (numatyta 8) |
| `IMG_ROOT` | kelias | kur išpakuotos nuotraukos (numatyta `data/raw/images`) |

```bash
# Windows (cmd)
set USE_GPU=1 && set MAX_IMGS=24 && python run_all.py
# Linux / macOS
USE_GPU=1 MAX_IMGS=24 python run_all.py
```

GPU atveju vietoj `onnxruntime` įdiekite `onnxruntime-gpu`. Pakeitus `MAX_IMGS`, ištrinkite
`data/processed/clip_parts/` ir `clip_scores.parquet`, kad CLIP būtų perskaičiuotas.

## Paleidimas su Docker

Reikia tik [Docker Desktop](https://www.docker.com/products/docker-desktop/) — Python ir bibliotekų
diegti nereikia. Visos komandos vykdomos projekto šakniniame aplanke.

**1. Sukurti image** (vieną kartą, ~3–5 min):

```bash
docker build -t nt-kainos .
```

**2. Paleisti treniravimą.** Projekto aplankas prijungiamas kaip volume (`-v`), todėl rezultatai
(`reports/`, `models/`, `data/processed/preds/`) atsiranda jūsų kompiuteryje.

| Terminalas | Komanda |
|---|---|
| PowerShell | `docker run --rm -v "${PWD}:/app" nt-kainos` |
| Windows cmd | `docker run --rm -v "%cd%:/app" nt-kainos` |
| Linux / macOS | `docker run --rm -v "$(pwd):/app" nt-kainos` |

Numatyta komanda — `python run_all.py --skip-images` (treniravimas su jau apskaičiuotais nuotraukų
požymiais, ~5–10 min). Rezultatai: `reports/results.csv`, `reports/ensemble.json`.

**Kitos komandos** (pridedamos image pavadinimo gale; pavyzdžiai PowerShell):

```powershell
# visas pipeline su nuotraukomis (parsisiųs 2,7 GB ir CLIP modelius, jei jų nėra)
docker run --rm -v "${PWD}:/app" nt-kainos python run_all.py

# vienas eksperimentas / eksperimentų sąrašas
docker run --rm -v "${PWD}:/app" nt-kainos python src/train.py --exp lgb_full
docker run --rm -v "${PWD}:/app" nt-kainos python src/train.py --list

# daugiau gijų ar nuotraukų objektui
docker run --rm -e N_JOBS=16 -e MAX_IMGS=24 -v "${PWD}:/app" nt-kainos python run_all.py

# interaktyvus terminalas konteineryje
docker run --rm -it -v "${PWD}:/app" nt-kainos bash
```

**Pastabos**

- Pakeitus kodą, image perkurti nereikia — su `-v` konteineris naudoja failus iš jūsų aplanko.
  Perkurti (`docker build`) reikia tik pakeitus `requirements.txt` arba `Dockerfile`.
- Be `-v` konteineris irgi veikia (kodas ir duomenys nukopijuoti į image), bet rezultatai lieka
  konteineryje ir su `--rm` dingsta.
- Docker Desktop → Settings → Resources: skirkite bent 4 GB RAM ir kuo daugiau CPU.
- Šis image skirtas CPU. GPU konteineryje reikia NVIDIA bazinio image (`nvidia/cuda`),
  `onnxruntime-gpu` ir `docker run --gpus all -e USE_GPU=1 ...`; paprasčiau GPU naudoti be Docker
  (žr. skyrių „Galingesnei įrangai“).

## Pipeline

| Žingsnis | Failas | Rezultatas |
|---|---|---|
| 1. Duomenys | `src/download_data.py` | trūkstami `data/raw/*` failai, CLIP ONNX modeliai |
| 2. Valymas, požymiai, fold'ai | `src/prepare.py` | `data/processed/base.parquet` |
| 3. Nuotraukų indeksas | `src/images_index.py` | išpakuoja `data/raw/images.tar.gz` → `data/raw/images/` |
| 4. CLIP | `src/img_clip.py`, `--finalize` | `clip_scores.parquet`, `clip_mean_emb.npy` |
| 5. Spalvos (K-means, savas) | `src/img_colors.py` | `colors.parquet` |
| 6. Eksperimentai (5-fold CV) | `src/train.py --exp ...` | `reports/results.csv` |
| 7. Galutiniai modeliai + test | `src/train.py --final --exp ...` | `models/*.joblib`, test prognozės |
| 8. Ansamblis | `src/ensemble.py` | `reports/ensemble.json` |

Visi žingsniai **tęsiami po nutrūkimo** (išsaugomi tarpiniai rezultatai).
Eksperimentų sąrašas: `python src/train.py --list`.

## Kas testuojama

`run_all.py` lygina ir skirtingus **modelius**, ir skirtingas **požymių kombinacijas**, o pabaigoje
geriausius modelius sujungia į **ansamblį**. Visi eksperimentai naudoja tuos pačius 5 fold'us,
todėl rezultatai tiesiogiai palyginami.

**1. Kryžminė validacija — 15 eksperimentų** (`src/train.py --exp ...`)

*a) Skirtingi modeliai:*

| Modelis | Eksperimentai |
|---|---|
| Naivus (vietovės kaina už m² × plotas) | `naive_ppm2` |
| Ridge (tiesinė regresija) | `ridge_tab` |
| Random Forest | `rf_tab` |
| KNN regresija (savas įgyvendinimas) | `knn_reg` |
| LightGBM | `lgb_*` (8 variantai) |
| CatBoost | `cat_full` |
| XGBoost | `xgb_full` |
| MLP (neuroninis tinklas) | `mlp_full` |

*b) Požymių kombinacijos (ablacija)* — tas pats LightGBM, kiekvienas žingsnis prideda po vieną
požymių grupę, kad matytųsi jos indėlis:

`lgb_basic` → `lgb_feat` (+`features` žymos) → `lgb_loc` (+vieta) → `lgb_text` (+aprašymai) →
`lgb_knn` (+KNN comps) → `lgb_colors` (+spalvos) → `lgb_clip` (+CLIP balai) → `lgb_full` (+CLIP embedding'ai)

**2. Galutinis apmokymas** (`src/train.py --final ...`) — `rf_tab`, `knn_reg`, `lgb_full`, `cat_full`,
`xgb_full` apmokomi ant viso train ir **vieną kartą** įvertinami atidėtame test rinkinyje (n = 1 799).

**3. Ansamblis** (`src/ensemble.py`) — LightGBM, CatBoost, XGBoost ir KNN prognozės sujungiamos
svertiniu vidurkiu. Svoriai (≥ 0, suma 1) ir bendras kainos daugiklis parenkami minimizuojant
OOF MAPE (ne test!), tada rezultatas patikrinamas test rinkinyje.

**Rezultatų failai:** `reports/results.csv` — visi CV eksperimentai; `reports/ensemble.json` —
ansamblio svoriai, OOF ir test metrikos.

## Metodika

- **Tikslas:** `log(price)`; metrikos: MAPE (pagrindinė), MdAPE, MAE €, RMSE ir R² log skalėje.
- **Validacija:** 15 % atidėtas test rinkinys + 5-fold `GroupKFold` likusiai daliai.
  Dublikatai (ta pati vieta, plotai, kambariai ir ~kaina; 257 grupės) visada tame pačiame fold'e.
- **Be tikslo nutekėjimo:** vietovės target encoding, kaina už m², KNN kaimynų kaina ir PCA
  skaičiuojami tik iš train dalies; train eilutėms — vidiniais (inner) fold'ais.
- **Duomenų pataisa:** 1 711 objektų be „N Bedroom“ pavadinime (sklypai, komercinės patalpos, studijos)
  CSV faile turi pasislinkusius stulpelius (plotas įrašytas miegamųjų lauke). `prepare.py` juos atstato.

### Požymiai

| Grupė | Aprašymas |
|---|---|
| Bazė | miegamieji, vonios, vidaus / išorės plotas (log), santykiai, objekto tipas iš pavadinimo |
| `features` | 145 žymų multi-hot („Private Pool“, „Sea Views“, …) |
| Vieta | OOF target encoding, kaina už m² vietovėje, tipas × regionas |
| Tekstas | regex žymės iš aprašymų (sea view, frontline, renovated, to reform, gated …) |
| KNN comps | savas brute-force KNN: 10 panašiausių objektų kainos (vidurkis, mediana, sklaida) |
| Spalvos | savas K-means (K=5) → HSV dalys: mėlyna, žalia, balta, tamsi, šilta; šviesumas, kontrastas |
| CLIP balai | ViT-B/32 zero-shot: baseinas, jūros vaizdas, moderni / sena virtuvė, prabangus interjeras … (max ir mean per nuotraukas) |
| CLIP embedding'ai | objekto nuotraukų vidurkis, PCA 24 komponentės |

## Rezultatai (5-fold CV, n = 10 223)

| Eksperimentas | MAPE % | MdAPE % | R² (log) |
|---|---|---|---|
| Naivus: vietovės kaina už m² × plotas | 58,5 | 31,3 | 0,558 |
| MLP (sklearn) | 47,7 | 31,1 | 0,706 |
| KNN regresija (savas) | 45,2 | 30,0 | 0,700 |
| Ridge | 38,3 | 23,9 | 0,756 |
| LightGBM — tik bazė | 35,6 | 24,6 | 0,794 |
| Random Forest — lentelė | 32,3 | 21,6 | 0,820 |
| LightGBM + `features` | 28,9 | 19,6 | 0,851 |
| + vietos kodavimas | 28,4 | 19,3 | 0,857 |
| + aprašymų tekstas | 28,0 | 19,1 | 0,860 |
| + KNN comps | 28,4 | 19,3 | 0,859 |
| + spalvos | 28,9 | 19,5 | 0,854 |
| + CLIP balai | 27,8 | 18,8 | 0,862 |
| **+ CLIP embedding'ai (LightGBM, visi požymiai)** | **27,7** | **18,6** | **0,863** |
| CatBoost — visi požymiai | 28,0 | 19,2 | 0,860 |
| XGBoost — visi požymiai | 28,9 | 19,4 | 0,851 |

Atidėtas test rinkinys (n = 1 799): LightGBM (visi požymiai) — **MAPE 27,96 %, R² (log) 0,870**;
Random Forest — 33,2 %. Ansamblio rezultatai — `reports/ensemble.json` po `run_all.py`.

## Struktūra

```
├── run_all.py               # visas pipeline
├── requirements.txt
├── Dockerfile, .dockerignore
├── src/
│   ├── config.py            # keliai, SEED, N_JOBS, USE_GPU
│   ├── download_data.py
│   ├── prepare.py
│   ├── images_index.py
│   ├── img_clip.py
│   ├── img_colors.py
│   ├── simple_tokenizer.py  # OpenAI CLIP tokenizeris (MIT licencija)
│   ├── train.py
│   └── ensemble.py
├── data/
│   ├── raw/                 # properties.csv, descriptions.tar.gz, readme.txt (images.tar.gz — ne git'e)
│   └── processed/           # base.parquet, CLIP ir spalvų požymiai
├── models/                  # ONNX ir .joblib (ne git'e, išskyrus BPE žodyną)
└── reports/                 # results.csv, ensemble.json, figures/
```

## Šaltiniai

- Fernandez de la Camara, R., & Tagarro Marti, J. M. (2024). *Real Estate Southern Spain 2024* [Data set].
  Zenodo. https://doi.org/10.5281/zenodo.10962212 (CC BY-NC-SA 4.0)
- Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision* (CLIP).
  ONNX eksportas: Qdrant/clip-ViT-B-32-vision, Qdrant/clip-ViT-B-32-text (HuggingFace).

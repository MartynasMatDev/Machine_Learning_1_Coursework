# NT kainos prognozavimas — Real Estate Southern Spain 2024

**P176B104 Mašininio mokymo algoritmai** · 1 inžinerinis projektas

Ispanijos pietų (Costa del Sol) nekilnojamojo turto kainos prognozė iš **lentelės požymių, aprašymo teksto ir
nuotraukų**: 12 022 objektai, ~212 tūkst. nuotraukų.

Pagrindinis modelis — **vienas daugiamodalis neuroninis tinklas** (PyTorch). Iš nuotraukų išgaunami kainą
lemiantys objektai (baseinas, jūros vaizdas, sodas, marmurinė vonia, moderni virtuvė …), kambarių tipai ir jų
kokybė, spalvų paletė, o tinklo dėmesio (attention) sluoksnis pats parenka svarbiausias nuotraukas.

| | Test MAPE | Test MdAPE | Test R² (log) | CV MAPE |
|---|---|---|---|---|
| **NN su nuotraukomis** (`nn_main`) | **24,15 %** | **17,55 %** | **0,845** | **24,38 %** |
| NN be nuotraukų (`nn_be_nuotrauku`) | 25,60 % | 18,65 % | 0,834 | 25,24 % |

Apmokyti svoriai yra repozitorijoje (`models/main/`, `models/nn_be_nuotrauku/`), todėl prognozei ir svetainei
**nieko mokyti nereikia**.

![Pagrindinio modelio schema](analysis/figures/modelio_schema.png)

## Turinys

1. [Greita pradžia (Docker)](#1-greita-pradžia-docker)
2. [Paleidimas be Docker](#2-paleidimas-be-docker)
3. [Svetainė](#3-svetainė)
4. [Repozitorijos struktūra](#4-repozitorijos-struktūra)
5. [Mokymas ir pipeline](#5-mokymas-ir-pipeline)
6. [Modelis](#6-modelis)
7. [Požymiai](#7-požymiai)
8. [Duomenų apdorojimas ir validacija](#8-duomenų-apdorojimas-ir-validacija)
9. [Rezultatai](#9-rezultatai)
10. [Ankstesnės versijos](#10-ankstesnės-versijos)
11. [Šaltiniai](#11-šaltiniai)

---

## 1. Greita pradžia (Docker)

Reikia tik [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Compose v2.20+, bent 4 GB RAM).
Visos komandos — iš projekto šakninio aplanko.

```bash
docker compose up --build                     # svetainė → http://localhost:8000
docker compose --profile models up --build    # pirma iš naujo apmokomi abu tinklai, tada paleidžiama svetainė
```

Pirmas build'as trunka kelias minutes: sukompiliuojamas frontend'as, įdiegiamas PyTorch (CPU) ir
parsisiunčiamas CLIP vaizdo modelis (~335 MB), todėl prognozė su nuotraukomis veikia iškart. Vėliau
naudojamas Docker kešas.

**Kitas prievadas** (jei 8000 užimtas — klaida `port is already allocated`):

```powershell
# Windows PowerShell
$env:PORT="8090"; docker compose up
```

```bash
# Linux / macOS
PORT=8090 docker compose up
```

**Greitesnis mokymas** be 5-fold CV (~10 min vietoj ~40 min CPU):

```powershell
$env:TRAIN_ARGS="--no-cv"; docker compose --profile models up --build     # PowerShell
```

```bash
TRAIN_ARGS=--no-cv docker compose --profile models up --build             # Linux / macOS
```

**Prognozė iš komandinės eilutės** per Docker:

```bash
docker compose --profile models run --rm models python models/predict.py --json examples/objektas.json
```

Mokymo rezultatai (`models/main/`, `models/nn_be_nuotrauku/`, `reports/`, `analysis/`) įrašomi tiesiai į
projekto aplanką; svetainė juos naudoja per volume'us.

| Failas | Paskirtis |
|---|---|
| `docker-compose.yml` | servisai `web` (svetainė) ir `models` (mokymas, profilis `models`) |
| `Dockerfile.web` | frontend build + CLIP modelis + FastAPI serveris |
| `Dockerfile` | mokymo aplinka (`run_all.py --skip-images`) |

## 2. Paleidimas be Docker

Python 3.11+ ir (svetainei) Node.js 20+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate          Linux / macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # be GPU; su NVIDIA GPU: pip install torch
pip install -r requirements.txt
```

### Prognozė

```bash
python models/predict.py --json examples/objektas.json
# {"price": 540627, "price_low": 410058, "price_high": 671196, "type": "apartment", ...}

python models/download_data.py --clip       # vienąkart: CLIP vaizdo modelis nuotraukoms (~350 MB)
python models/predict.py --json examples/objektas.json --images foto1.jpg foto2.jpg --details
```

```python
import sys; sys.path.insert(0, "models")
from predict import Predictor

model = Predictor()                                    # įkeliama vieną kartą (~3 s)
model.predict_one({"location": "Estepona, Costa del Sol", "title": "4 Bedroom Detached Villa",
                   "bedrooms": 4, "bathrooms": 3, "indoor": 320, "outdoor": 1200,
                   "features": ["Private Pool", "Sea Views"], "description": "..."},
                  images=["a.jpg", "b.jpg"])           # nuotraukos neprivalomos
```

Įvesties laukai ir rezultato formatas — [models/README.md](models/README.md#prognozė-inference).

### Svetainė

```bash
./serve.sh      # Linux / macOS / Git Bash: .venv + frontend build + FastAPI → http://127.0.0.1:8000
./dev.sh        # kūrimui: FastAPI --reload (:8000) + Vite su karštu perkrovimu → http://localhost:5173
```

Windows PowerShell (rankiniu būdu, aktyvavus `.venv`):

```powershell
pip install -r backend/requirements.txt
cd frontend; npm ci; npm run build; cd ..
uvicorn backend.app.main:app --port 8000
```

Testai: `python -m pytest backend/tests`. API dokumentacija: `http://localhost:8000/api/docs`.

## 3. Svetainė

React + Vite + TypeScript su IBM Carbon Design System; backend'as — FastAPI
([backend/README.md](backend/README.md), [frontend/README.md](frontend/README.md)). Vienas puslapis lietuvių kalba:

| Sekcija | Turinys |
|---|---|
| **Modeliai** | NN su nuotraukomis ir NN be nuotraukų: veikimas, tinklo animacija, gyva test statistika (segmentai, prognozė vs tikra kaina, paklaidų pasiskirstymas) |
| **Duomenys** | kaip apdoroti duomenys: nuo neapdoroto CSV iki mokymo, train / fold'ai / test, apsauga nuo nutekėjimo |
| **Požymiai** | kiek požymių naudoja kiekvienas tinklas ir kaip gauta kiekviena grupė |
| **Prognozė** | kaina pasirinktu tinklu su intervalu, žymų įtaka, kainos kreivė pagal plotą; įkėlus nuotraukas — atpažinti objektai, kambarių sudėtis ir **ištraukta spalvų paletė** (5 K-means spalvos kiekvienai nuotraukai + modelio `col_*` vidurkiai) |
| **Palyginimas** | abu tinklai + kitos grupės Random Forest (~30 %) kaip atskaitos taškas |

Pagrindiniai API endpoint'ai: `GET /api/health`, `/api/models`, `/api/stats`, `/api/options`;
`POST /api/predict` (JSON) ir `POST /api/predict/images` (multipart su nuotraukomis). Visas sąrašas ir
nustatymai (`NT_MAX_IMAGES`, `NT_MAX_IMAGE_MB`, …) — [backend/README.md](backend/README.md).

## 4. Repozitorijos struktūra

```
├── README.md
├── run_all.py                  # visas mokymo pipeline vienu paleidimu
├── requirements.txt            # Python bibliotekos (fiksuotos versijos)
├── examples/objektas.json      # prognozės įvesties pavyzdys
│
├── models/                     # modelio kodas ir svoriai (žr. models/README.md)
│   ├── config.py, download_data.py, prepare.py, geo.py                       # duomenys ir požymiai
│   ├── images_index.py, img_clip.py, img_colors.py, simple_tokenizer.py      # nuotraukų požymiai
│   ├── features.py             # tinklo įvesties lentelė (vietovių kodavimai, TF-IDF → SVD)
│   ├── nn.py                   # neuroninis tinklas: mokymas, CV, svorių išsaugojimas
│   ├── predict.py              # prognozė naujam objektui (Predictor)
│   ├── clip/                   # CLIP ONNX modeliai (ne git'e) + tokenizerio žodynas
│   ├── main/                   # ★ NN su nuotraukomis: nn_main.pt, state.joblib, manifest.json
│   └── nn_be_nuotrauku/        # NN be nuotraukų (tas pats formatas)
│
├── data/
│   ├── raw/                    # properties.csv, descriptions.tar.gz, readme.txt (images.tar.gz — ne git'e)
│   └── processed/              # base.parquet, CLIP ir spalvų požymiai, nn/ (nuotraukų embedding'ai)
│
├── analysis/                   # EDA.md, RESULTS.md, eda.py, results_analysis.py, figures/, photo_demo/
├── reports/results.csv         # CV ir test rezultatai
├── experiments/                # ankstesnės versijos (v1, v2, v3 ansamblis) su kodu ir rezultatais
│
├── backend/                    # FastAPI: API + frontend pateikimas, testai
├── frontend/                   # React + Vite + TypeScript, IBM Carbon
├── docker-compose.yml, Dockerfile.web, Dockerfile, .dockerignore, Dockerfile.web.dockerignore
└── serve.sh, dev.sh            # svetainė be Docker
```

## 5. Mokymas ir pipeline

Repozitorijoje jau yra duomenų lentelė, aprašymai ir apskaičiuoti nuotraukų požymiai, todėl mokymui nieko
parsisiųsti nereikia. Nuotraukos (2,7 GB) ir CLIP ONNX modeliai į GitHub netelpa — jų reikia tik perskaičiuojant
nuotraukų požymius arba prognozuojant su naujomis nuotraukomis.

```bash
python run_all.py --skip-images            # mokymas su esamais nuotraukų požymiais (~40 min CPU)
python run_all.py --skip-images --no-cv    # tik galutiniai modeliai + test (~10 min)
python run_all.py --only-train             # tik tinklo mokymas + analizė
python run_all.py                          # viskas nuo nulio, įskaitant 2,7 GB nuotraukų apdorojimą
```

| Žingsnis | Failas | Rezultatas |
|---|---|---|
| 1. Duomenys | `models/download_data.py` | trūkstami `data/raw/*`, CLIP ONNX modeliai |
| 2. Valymas, požymiai, fold'ai | `models/prepare.py` (+ `geo.py`) | `base.parquet`, `feature_tags.json` |
| 3. Nuotraukų indeksas | `models/images_index.py` | `data/raw/images/` |
| 4. CLIP objektai, kambariai, embedding'ai | `models/img_clip.py` (+ `--finalize`) | `clip_scores.parquet`, `clip_parts/`, `clip_prompt_emb.npy` |
| 5. Spalvų paletė (savas K-means) | `models/img_colors.py` | `colors.parquet` |
| 6. Neuroninis tinklas | `models/nn.py --final`, `models/nn.py` | `models/main/`, `models/nn_be_nuotrauku/`, `reports/results.csv` |
| 7. Analizė | `analysis/eda.py`, `analysis/results_analysis.py` | `analysis/EDA.md`, `analysis/RESULTS.md` |

Visi žingsniai tęsiami po nutrūkimo (tarpiniai rezultatai išsaugomi).

| Aplinkos kintamasis | Pavyzdys | Ką daro |
|---|---|---|
| `USE_GPU` | `1` | tinklo mokymas ant CUDA GPU, CLIP per `onnxruntime-gpu` |
| `N_JOBS` | `16` | gijų skaičius (numatyta — visi branduoliai) |
| `MAX_IMGS` | `24` | kiek nuotraukų objektui naudoja CLIP (numatyta 16) |
| `IMG_ROOT` | kelias | kur išpakuotos nuotraukos (numatyta `data/raw/images`) |

## 6. Modelis

`models/nn.py`, eksperimentas `nn_main`:

| Dalis | Kas |
|---|---|
| Lentelės šaka | skaitiniai požymiai → mediana + trūkumo žymės + QuantileTransformer; kategorijos (vietovė, tipas, savivaldybė …) → embedding'ai; MLP 512 → 256 su BatchNorm, SiLU, Dropout 0,2 |
| Nuotraukų šaka | iki 16 nuotraukų CLIP ViT-B/32 embedding'ų → **gated attention MIL** (Ilse et al., 2018): tinklas išmoksta nuotraukų svorius → 128 |
| Galva | concat (384) → 128 → 1 = log(kaina) |
| Nuostoliai | tiesiogiai MAPE: mean(\|exp(ŷ − y) − 1\|) |
| Mokymas | AdamW (lr 2·10⁻³, wd 10⁻⁴), OneCycle, batch 256, iki 200 epochų, early stopping pagal vidinį 10 % pjūvį (patience 25) |
| Ansamblis | to paties tinklo 3 seed'ų vidurkis (42, 7, 2024) |

`nn_be_nuotrauku` — tas pats tinklas be nuotraukų šakos ir be nuotraukų požymių (abliacija: skirtumas = nuotraukų indėlis).

## 7. Požymiai

| Grupė | Aprašymas |
|---|---|
| Bazė | miegamieji, vonios, pastato / sklypo plotas (log), santykiai, tipas iš pavadinimo, žemės žymė |
| `features` žymos | 145 žymų multi-hot („Private Pool“, „Sea Views“ …) |
| Vieta | target encoding (vidutinė log-kaina, kaina už m²) vietovei, regionui, savivaldybei, tipas × regionas, rūšis × savivaldybė; kainų kvartiliai ir sklaida; geografija (GeoNames): koordinatės, atstumai iki Marbeljos, Malagos ir pakrantės |
| Aprašymas | 30 regex žymių (sea view, frontline, renovated, leasehold, rustic …), skaičiai (plotai, atstumas iki paplūdimio, statybos metai), TF-IDF (1–2 gramos) → 32 SVD komponentės |
| Nuotraukų objektai | CLIP zero-shot: 28 užklausos (privatus baseinas, jūros vaizdas, sodas, moderni / sena virtuvė, prabangi svetainė, marmurinė vonia, golfo laukas …) — max ir vidurkis per nuotraukas |
| Kambariai ir kokybė | kiekviena nuotrauka priskiriama tipui (fasadas, svetainė, virtuvė, vonia, miegamasis, baseinas, planas …); tipų dalys; kokybė to tipo nuotraukose; prabangos indeksas |
| Spalvų paletė | savas K-means (K = 5) kiekvienai nuotraukai (iki 8 objektui) → spalvų grupių dalys: mėlyna (jūra, baseinas), žalia (sodas), balta, tamsi, šilta, pilka; šviesumas, sodrumas, kontrastas |
| Nuotraukų embedding'ai | iki 16 CLIP vektorių → tinklo dėmesio šaka |

## 8. Duomenų apdorojimas ir validacija

- **Stulpelių poslinkio pataisa:** 1 711 objektų be „N Bedroom“ pavadinime CSV faile turi pasislinkusius stulpelius.
- **Pastato ir sklypo plotas atskirai:** sklypams vienintelis skaičius yra sklypo plotas; trūkstami plotai užpildomi iš aprašymo.
- **Triukšmo valymas:** 18 akivaizdžiai neįtikėtinų įrašų pašalinami **tik iš mokymo**.
- **Tikslas** `log(price)`; metrikos: MAPE (pagrindinė), MdAPE, R² log skalėje.
- **Padalijimas:** 15 % atidėtas test rinkinys (1 799 objektai) + 5 grupiniai fold'ai likusiai daliai; dublikatai visada tame pačiame fold'e.
- **Be nutekėjimo:** vietovių kodavimai, normalizavimas ir TF-IDF / SVD skaičiuojami tik iš mokymo dalies; early stopping — pagal vidinį pjūvį, ne pagal test.

Plačiau — [analysis/EDA.md](analysis/EDA.md).

## 9. Rezultatai

| Modelis | CV MAPE (5-fold) | Test MAPE | Test MdAPE | Test R² (log) |
|---|---|---|---|---|
| **NN su nuotraukomis (`nn_main`)** | **24,38 %** | **24,15 %** | **17,55 %** | **0,845** |
| NN be nuotraukų (`nn_be_nuotrauku`) | 25,24 % | 25,60 % | 18,65 % | 0,834 |

- Nuotraukos sumažina paklaidą **1,45 p. p.** (test) / 0,9 p. p. (CV); 54 % test objektų prognozė su nuotraukomis tikslesnė.
- Test MAPE pagal segmentą (su nuotraukomis): butai 17,8 %, namai 23,3 %, sklypai 44,3 %, komercinės / kita 53,7 %.
- 56 % prognozių patenka į ±20 % nuo tikros kainos.
- Permutacinė požymių grupių svarba (MAPE padidėjimas): dydis +43,4 p. p., vieta +15,2, žymos +14,1,
  nuotraukų dėmesio šaka +5,3, aprašymas +3,9, nuotraukų objektai +1,5, spalvų paletė +0,2.
- Iš nuotraukų požymių kainai svarbiausi: golfo aplinka, vonios ir virtuvės nuotraukų dalis, interjero kokybė
  (prabangi svetainė, moderni virtuvė, marmurinė vonia), jūros vaizdas.

Visi grafikai ir analizė — **[analysis/RESULTS.md](analysis/RESULTS.md)**.

![Palyginimas su ankstesnėmis versijomis](analysis/figures/res_01_palyginimas.png)

![Svarbiausi nuotraukų požymiai](analysis/figures/res_07_nuotrauku_pozymiai.png)

## 10. Ankstesnės versijos

Visi ankstesni modeliai, jų kodas ir rezultatai — **[experiments/](experiments/README.md)**:

| Versija | Modelis | Test MAPE |
|---|---|---|
| [v1 bazinis](experiments/v1_bazinis/) | LightGBM, CatBoost, KNN ansamblis | 26,00 % |
| [v2 tekstas, geo, Optuna](experiments/v2_tekstas_geo_optuna/) | medžių modelių ansamblis | 23,78 % |
| [v3 ansamblis](experiments/v3_ansamblis/) | 10 modelių (LightGBM, CatBoost, XGBoost, KNN + 4 neuroniniai tinklai) | 22,81 % |
| **galutinis** | **vienas neuroninis tinklas** | **24,15 %** |

v3 ansamblis ~1,3 p. p. tikslesnis, bet sudėtas iš 10 skirtingų modelių. Galutinis modelis — vienas tinklas,
kurį paprasta išsaugoti, paaiškinti ir naudoti prognozei svetainėje.

## 11. Šaltiniai

- Fernandez de la Camara, R., & Tagarro Marti, J. M. (2024). *Real Estate Southern Spain 2024* [Data set].
  Zenodo. https://doi.org/10.5281/zenodo.10962212 (CC BY-NC-SA 4.0)
- Ilse, M., Tomczak, J., & Welling, M. (2018). *Attention-based Deep Multiple Instance Learning*. ICML.
- Radford, A. et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision* (CLIP).
  ONNX eksportas: Qdrant/clip-ViT-B-32-vision, Qdrant/clip-ViT-B-32-text (HuggingFace).
- GeoNames (cities1000), per Python paketą `reverse_geocoder` — CC BY 4.0.

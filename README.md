# NT kainos prognozavimas — Real Estate Southern Spain 2024

P176B104 Mašininio mokymo algoritmai, 1 inžinerinis projektas.
Ispanijos pietų (Costa del Sol) nekilnojamojo turto kainos prognozė iš **lentelės požymių, aprašymo teksto ir
nuotraukų**: 12 022 objektai, 212 tūkst. nuotraukų.

**Pagrindinis modelis — vienas daugiamodalis neuroninis tinklas (PyTorch).** Iš nuotraukų išgaunami kainą
lemiantys objektai (baseinas, jūros vaizdas, sodas, marmurinė vonia, moderni virtuvė …), kambarių tipai ir
jų kokybė, spalvų paletė, o tinklo dėmesio sluoksnis pats parenka svarbiausias nuotraukas.
**Test MAPE 24,15 %**, MdAPE 17,55 %, R² (log) 0,845. Apmokyti svoriai — `models/main/`,
prognozė naujam objektui — `models/predict.py`.

![Pagrindinio modelio schema](analysis/figures/modelio_schema.png)

## Turinys

- [Greita pradžia: prognozė](#greita-pradžia-prognozė)
- [Svetainė: modeliai, prognozė, palyginimas](#svetainė-modeliai-prognozė-palyginimas)
- [Repozitorijos struktūra](#repozitorijos-struktūra)
- [Mokymas](#mokymas)
- [Pipeline](#pipeline)
- [Modelis](#modelis) · [Požymiai](#požymiai) · [Duomenų apdorojimas](#duomenų-apdorojimas) · [Validacija](#validacija)
- [Rezultatai](#rezultatai)
- [Ankstesnės versijos ir eksperimentai](#ankstesnės-versijos-ir-eksperimentai)
- [Šaltiniai](#šaltiniai)

## Greita pradžia: prognozė

Apmokytas modelis yra repozitorijoje — nieko treniruoti nereikia.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # (jei nėra NVIDIA GPU)
pip install -r requirements.txt

python models/predict.py --json examples/objektas.json
# {"price": 540627, "price_low": 410058, "price_high": 671196, "type": "apartment", ...}

python models/predict.py --json examples/objektas.json --images foto1.jpg foto2.jpg --details
```

```python
import sys; sys.path.insert(0, "models")
from predict import Predictor

model = Predictor()                                    # įkeliama vieną kartą (~3 s)
model.predict_one({"location": "Estepona, Costa del Sol", "title": "4 Bedroom Detached Villa",
                   "bedrooms": 4, "bathrooms": 3, "indoor": 320, "outdoor": 1200,
                   "features": ["Private Pool", "Sea Views"], "description": "..."},
                  images=["a.jpg", "b.jpg"])
```

Nuotraukoms iš failų reikia CLIP ONNX modelio (`python models/download_data.py --clip` jį parsisiunčia; Docker vaizde jau įdėtas).
Laukų aprašymas ir rezultato formatas — [models/README.md](models/README.md#prognozė-inference).

## Svetainė: modeliai, prognozė, palyginimas

```bash
docker compose up --build                       # tik svetainė → http://localhost:8000
docker compose --profile models up --build      # pirma apmokomi abu tinklai, tada paleidžiama svetainė
```

Reikia tik Docker (Compose v2.20+). Pirmas build'as trunka kelias minutes: sukompiliuojamas frontend'as,
įdiegiamas PyTorch (CPU) ir parsisiunčiamas CLIP vaizdo modelis (~335 MB), todėl prognozė su nuotraukomis
veikia iškart. Kitas prievadas: `PORT=8080 docker compose up`. Greitesnis mokymas be 5-fold CV:
`TRAIN_ARGS=--no-cv docker compose --profile models up --build` (be CV ~10 min, su CV ~40 min CPU).

Be Docker: `./serve.sh` (paruošia .venv, sukompiliuoja frontend'ą, paleidžia serverį) arba `./dev.sh`
(FastAPI --reload + Vite). Nuotraukoms lokaliai: `python models/download_data.py --clip`.

React + Vite + TypeScript su IBM Carbon Design System, backend'as — FastAPI ([backend/README.md](backend/README.md)).
Vienas puslapis (lietuvių k.) su sekcijomis: **Modeliai** (du dideli blokai — NN su nuotraukomis ir NN be
nuotraukų, jų veikimas ir gyva test statistika), **Duomenys** (kaip apdoroti), **Požymiai** (kiek ir kaip gauti),
**Prognozė** pasirinktu tinklu su paaiškinimu ir **Palyginimas** (abu tinklai + kitos grupės Random Forest atskaitai)
([frontend/README.md](frontend/README.md)).

## Repozitorijos struktūra

```
├── README.md
├── run_all.py                 # visas pipeline vienu paleidimu
├── requirements.txt, Dockerfile, .dockerignore
├── examples/objektas.json     # prognozės įvesties pavyzdys
│
├── models/                    # MAIN modelis (žr. models/README.md)
│   ├── config.py, download_data.py, prepare.py, geo.py          # duomenys ir požymiai
│   ├── images_index.py, img_clip.py, img_colors.py, simple_tokenizer.py   # nuotraukų požymiai
│   ├── features.py            # tinklo įvesties lentelė (vietovių kodavimai, TF-IDF → SVD)
│   ├── nn.py                  # neuroninis tinklas: mokymas, CV, svorių išsaugojimas
│   ├── predict.py             # prognozė naujam objektui
│   ├── clip/                  # CLIP ONNX modeliai (ne git'e) + tokenizerio žodynas
│   ├── main/                  # ★ NN su nuotraukomis: svoriai + būsena prognozei (nn_main.pt, state.joblib, manifest.json)
│   └── nn_be_nuotrauku/       # NN be nuotraukų (tas pats formatas) — palyginimui ir svetainei
│
├── data/
│   ├── raw/                   # properties.csv, descriptions.tar.gz, readme.txt (images.tar.gz — ne git'e)
│   └── processed/             # base.parquet, CLIP ir spalvų požymiai, nn/ (nuotraukų embedding'ai tinklui)
│
├── analysis/                  # EDA.md, RESULTS.md, eda.py, results_analysis.py, figures/
├── reports/results.csv        # neuroninio tinklo CV ir test rezultatai
├── experiments/               # VISOS ankstesnės versijos ir jų rezultatai (v1, v2, v3 ansamblis)
│
├── docker-compose.yml, Dockerfile.web   # svetainė per Docker (docker compose up)
├── serve.sh, dev.sh           # svetainės paleidimas be Docker (produkcinis / kūrimo)
├── backend/                   # FastAPI servisas: API + frontend pateikimas, testai
└── frontend/                  # React + Vite + TypeScript, IBM Carbon (White)
```

## Mokymas

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # be GPU; su NVIDIA GPU: pip install torch
pip install -r requirements.txt

python run_all.py --skip-images    # mokymas su repozitorijoje esančiais nuotraukų požymiais (~40 min CPU)
python run_all.py --skip-images --no-cv   # tik galutinis modelis + test (~10 min)
python run_all.py                  # viskas nuo nulio, įskaitant 2,7 GB nuotraukų apdorojimą
```

Atskiri žingsniai:

```bash
python models/prepare.py                 # duomenų valymas ir požymiai
python models/nn.py --final              # apmokyti → models/main/ + test įvertinimas
python models/nn.py                      # 5-fold CV
python analysis/eda.py                   # duomenų analizės grafikai
python analysis/results_analysis.py      # rezultatų grafikai
```

Repozitorijoje jau yra duomenų lentelė, aprašymai ir apskaičiuoti nuotraukų požymiai, todėl mokymui
**nieko parsisiųsti nereikia**. Nuotraukos (2,7 GB) ir CLIP ONNX modeliai į GitHub netelpa — jų reikia tik
perskaičiuojant nuotraukų požymius arba prognozuojant su naujomis nuotraukomis.

| Kintamasis | Reikšmė | Ką daro |
|---|---|---|
| `USE_GPU` | `1` | tinklo mokymas ant CUDA GPU, CLIP per `onnxruntime-gpu` |
| `N_JOBS` | pvz. `16` | gijų skaičius (pagal nutylėjimą — visi branduoliai) |
| `MAX_IMGS` | pvz. `24` | kiek nuotraukų objektui naudoja CLIP (numatyta 16) |
| `IMG_ROOT` | kelias | kur išpakuotos nuotraukos (numatyta `data/raw/images`) |

### Docker

```bash
docker compose --profile models up --build    # mokymas (run_all.py --skip-images) + svetainė
docker compose run --rm models python models/predict.py --json examples/objektas.json
```

Rezultatai (`models/main/`, `models/nn_be_nuotrauku/`, `reports/`, `analysis/`) įrašomi į jūsų projekto aplanką.
Docker Desktop → Settings → Resources: bent 4 GB RAM.

## Pipeline

| Žingsnis | Failas | Rezultatas |
|---|---|---|
| 1. Duomenys | `models/download_data.py` | trūkstami `data/raw/*` failai, CLIP ONNX modeliai |
| 2. Valymas, požymiai, fold'ai | `models/prepare.py` (+ `geo.py`) | `base.parquet`, `feature_tags.json` |
| 3. Nuotraukų indeksas | `models/images_index.py` | `data/raw/images/` |
| 4. CLIP objektai, kambariai, embedding'ai | `models/img_clip.py`, `--finalize` | `clip_scores.parquet`, `clip_parts/`, `clip_prompt_emb.npy` |
| 5. Spalvų paletė (savas K-means) | `models/img_colors.py` | `colors.parquet` |
| 6. Neuroninis tinklas | `models/nn.py --final`, `models/nn.py` | `models/main/`, `reports/results.csv` |
| 7. Analizė | `analysis/eda.py`, `analysis/results_analysis.py` | `analysis/EDA.md`, `analysis/RESULTS.md` |

Visi žingsniai tęsiami po nutrūkimo (išsaugomi tarpiniai rezultatai).

## Modelis

`models/nn.py`, eksperimentas `nn_main`:

| Dalis | Kas |
|---|---|
| Lentelės šaka | skaitiniai požymiai → mediana + trūkumo žymės + QuantileTransformer; kategorijos (vietovė, tipas, savivaldybė …) → embedding'ai; MLP 512 → 256 su BatchNorm, SiLU, Dropout 0,2 |
| Nuotraukų šaka | iki 16 nuotraukų CLIP ViT-B/32 embedding'ų → **gated attention MIL** (Ilse et al., 2018): tinklas išmoksta nuotraukų svorius → 128 |
| Galva | concat (384) → 128 → 1 = log(kaina) |
| Nuostoliai | **tiesiogiai MAPE**: mean(\|exp(ŷ − y) − 1\|) |
| Mokymas | AdamW (lr 2·10⁻³, wd 10⁻⁴), OneCycle, batch 256, iki 200 epochų, early stopping pagal vidinį 10 % pjūvį (patience 25) |
| Ansamblis | tik to paties tinklo 3 seed'ų vidurkis (42, 7, 2024) |

## Požymiai

| Grupė | Aprašymas |
|---|---|
| Bazė | miegamieji, vonios, pastato / sklypo plotas (log), santykiai, tipas iš pavadinimo, žemės žymė |
| `features` | 145 žymų multi-hot („Private Pool“, „Sea Views“ …) |
| Vieta | target encoding (vidutinė log-kaina, kaina už m²) vietovei, regionui, savivaldybei, tipas × regionas, rūšis × savivaldybė; kainų kvartiliai ir sklaida; geografija (GeoNames): koordinatės, atstumai iki Marbeljos, Malagos ir pakrantės |
| Aprašymas | 30 regex žymių (sea view, frontline, renovated, leasehold, rustic …), skaičiai (plotai, atstumas iki paplūdimio, statybos metai), TF-IDF (1–2 gramos) → 32 SVD komponentės |
| **Nuotraukų objektai** | CLIP zero-shot: 28 užklausos (privatus baseinas, jūros vaizdas, didelis sodas, moderni / sena virtuvė, prabangi svetainė, marmurinė vonia, golfo laukas, kalnų vaizdas, terasa, daugiabutis, kaimo namas, tuščias / mažas kambarys …) — max ir vidurkis per nuotraukas |
| **Kambariai ir kokybė** | kiekviena nuotrauka priskiriama tipui (fasadas, svetainė, virtuvė, vonia, miegamasis, baseinas, planas, vaizdas iš oro …); tipų dalys; kokybė tik to tipo nuotraukose (pvz. virtuvės modernumas); prabangos indeksas |
| **Spalvų paletė** | savas K-means (K = 5) kiekvienai nuotraukai → HSV dalys: mėlyna (jūra, baseinas), žalia (sodas), balta, tamsi, šilta, pilka; šviesumas, sotis, kontrastas |
| **Nuotraukų embedding'ai** | visi iki 16 CLIP vektorių → tinklo dėmesio šaka |

## Duomenų apdorojimas

- **Stulpelių poslinkio pataisa:** 1 711 objektų be „N Bedroom“ pavadinime CSV faile turi pasislinkusius stulpelius.
- **Pastato ir sklypo plotas atskirai:** sklypams vienintelis skaičius yra sklypo plotas; trūkstami plotai
  užpildomi iš aprašymo.
- **Triukšmo valymas:** 18 akivaizdžiai neįtikėtinų įrašų pašalinami **tik iš mokymo**.
- Plačiau — [analysis/EDA.md](analysis/EDA.md).

## Validacija

- Tikslas `log(price)`; metrikos: MAPE (pagrindinė), MdAPE, R² log skalėje.
- 15 % atidėtas test rinkinys (1 799 objektai) + 5 grupiniai fold'ai likusiai daliai; dublikatai visada tame
  pačiame fold'e; savas deterministinis skirstymas.
- **Be nutekėjimo:** vietovių kodavimai skaičiuojami tik iš mokymo dalies (mokymo eilutėms — vidiniais fold'ais),
  normalizavimas ir TF-IDF / SVD — tik iš mokymo duomenų; early stopping — pagal vidinį pjūvį, ne pagal test.

## Rezultatai

| Modelis | CV MAPE (5-fold) | Test MAPE | Test MdAPE | Test R² (log) |
|---|---|---|---|---|
| **NN su nuotraukomis (`nn_main`, main)** | **24,38 %** | **24,15 %** | **17,55 %** | 0,845 |
| NN be nuotraukų (`nn_be_nuotrauku`) | 25,24 % | 25,60 % | 18,65 % | 0,834 |

Nuotraukų požymiai sumažina paklaidą 1,45 p. p. (test) / 0,9 p. p. (CV): butai 19,0 → 17,8 %, namai 25,0 → 23,3 %, komercinės / kita 57,4 → 53,7 %; 54 % test objektų prognozė su nuotraukomis tikslesnė. Test MAPE pagal segmentą: butai 17,8 %, namai 23,3 %, sklypai 44,3 %, komercinės / kita 53,7 %; 56 % prognozių patenka į ±20 % nuo tikros kainos.

Iš nuotraukų požymių kainai svarbiausi: golfo aplinka, vonios ir virtuvės nuotraukų dalis, interjero kokybė (prabangi svetainė, moderni virtuvė, marmurinė vonia), jūros vaizdas; tinklo dėmesio šaka per nuotraukų embedding'us — +5,3 p. p. MAPE, jei ją sugadinti. Paklaida pagal segmentą, požymių svarba (kurie
nuotraukų objektai labiausiai lemia kainą) ir kiti grafikai — **[analysis/RESULTS.md](analysis/RESULTS.md)**.

![](analysis/figures/res_01_palyginimas.png)

![](analysis/figures/res_07_nuotrauku_pozymiai.png)

## Ankstesnės versijos ir eksperimentai

Visi ankstesni modeliai, jų kodas ir rezultatai — **[experiments/](experiments/README.md)**:

| Versija | Modelis | Test MAPE |
|---|---|---|
| [v1 bazinis](experiments/v1_bazinis/) | LightGBM, CatBoost, KNN ansamblis | 26,00 % |
| [v2 tekstas, geo, Optuna](experiments/v2_tekstas_geo_optuna/) | medžių modelių ansamblis | 23,78 % |
| [v3 ansamblis](experiments/v3_ansamblis/) | 10 modelių (LightGBM, CatBoost, XGBoost, KNN + 4 neuroniniai tinklai) ansamblis, 29 eksperimentai | 22,81 % |
| **main** | **vienas neuroninis tinklas** | **24,15 %** |

v3 ansamblis yra ~1,3 p. p. tikslesnis, bet sudėtas iš 10 skirtingų modelių; pagrindinis modelis — vienas
tinklas, kurį paprasta išsaugoti, paaiškinti ir naudoti prognozei.

## Šaltiniai

- Fernandez de la Camara, R., & Tagarro Marti, J. M. (2024). *Real Estate Southern Spain 2024* [Data set].
  Zenodo. https://doi.org/10.5281/zenodo.10962212 (CC BY-NC-SA 4.0)
- Ilse, Tomczak, Welling (2018). *Attention-based Deep Multiple Instance Learning*.
- Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision* (CLIP).
  ONNX eksportas: Qdrant/clip-ViT-B-32-vision, Qdrant/clip-ViT-B-32-text (HuggingFace).
- GeoNames (cities1000), per Python paketą `reverse_geocoder` — CC BY 4.0.

# v3 — medžių modelių ir neuroninių tinklų ansamblis (2026-12-09)

> **Archyvas.** Tai buvusio pagrindinio modelio (v3) aprašymas, perkeltas iš pagrindinio README, kai
> pagrindiniu modeliu tapo vienas neuroninis tinklas. Kodas — [`code/`](code/) (`train.py`, `tune.py`,
> `ensemble.py`, `nn.py`, `run_all.py`, `results_analysis.py`), rezultatai — `results.csv`, `ensemble.json`,
> `best_params_lgb.json`, `optuna_lgb_trials.csv`, rezultatų analizė — [`RESULTS.md`](RESULTS.md) ir `figures/`,
> apmokyti medžių modeliai — `models/` (ne git'e), OOF / test prognozės — `preds/` (ne git'e).
> Žemiau esantys keliai (`models/train.py`, `reports/` …) nurodo, kur failai buvo tuo metu.
> Kodas `code/` aplanke naudoja senus importus (`from train import …`); norint paleisti, jį reikia nukopijuoti
> atgal į `models/`.


P176B104 Mašininio mokymo algoritmai, 1 inžinerinis projektas.
Ispanijos pietų (Costa del Sol) nekilnojamojo turto kainos prognozė iš **lentelės požymių, aprašymo teksto ir
nuotraukų**: 12 022 objektai, 212 tūkst. nuotraukų.

**Pagrindinis modelis — medžių modelių (LightGBM, CatBoost, XGBoost, KNN) ir neuroninių tinklų (PyTorch, su
nuotraukų dėmesio mechanizmu) ansamblis. Test MAPE 22,81 %**, MdAPE 16,03 %, R² (log) 0,872.

![](figures/res_08_versiju_istorija.png)

## Turinys

- [Pagrindinis modelis](#pagrindinis-modelis)
- [Repozitorijos struktūra](#repozitorijos-struktūra)
- [Paleidimas](#paleidimas)
- [Pipeline](#pipeline)
- [Kas testuojama](#kas-testuojama)
- [Metodika](#metodika) · [Duomenų apdorojimas](#duomenų-apdorojimas) · [Požymiai](#požymiai)
- [Rezultatai](#rezultatai-5-fold-cv-n--10-223)
- [Analizė ir grafikai](#analizė-ir-grafikai)
- [Ankstesnės versijos](#ankstesnės-versijos)
- [Šaltiniai](#šaltiniai)

## Pagrindinis modelis

![Pagrindinio modelio schema](figures/modelio_schema.png)

| | |
|---|---|
| Ansamblio nariai ir svoriai | `lgb_seeds` 0,22 · `nn_huber` 0,18 · `nn_img` 0,17 · `cat_sel` 0,15 · `nn_multi` 0,13 · `xgb_full` 0,06 · `cat_full` 0,05 · `nn_mlp` 0,03 |
| Segmentų daugikliai | butai ×0,97 · namai ×0,97 · sklypai ×0,88 · komercinės / kita ×0,84 |
| Test MAPE pagal segmentą | butai 17,0 % · namai 21,6 % · sklypai 43,5 % · komercinės / kita 50,5 % |
| Kur aprašytas | `reports/ensemble.json` (svoriai, daugikliai, OOF ir test metrikos), `models/ensemble.py` |
| Kaip atkurti | `python run_all.py --skip-images` |

Visi svoriai ir daugikliai parinkti pagal kryžminės validacijos (OOF) prognozes; atidėtas test rinkinys
(1 799 objektai) naudotas tik galutiniam įvertinimui.

## Repozitorijos struktūra

```
├── README.md
├── run_all.py                 # visas pipeline vienu paleidimu
├── requirements.txt, Dockerfile, .dockerignore
│
├── models/                    # MAIN modelis: kodas + modelių failai (žr. models/README.md)
│   ├── config.py              # keliai, SEED, N_JOBS, USE_GPU
│   ├── download_data.py       # duomenų ir CLIP modelių parsisiuntimas
│   ├── prepare.py             # valymas, požymiai, fold'ai  → data/processed/base.parquet
│   ├── geo.py                 # vietovė → savivaldybė → koordinatės (GeoNames)
│   ├── images_index.py        # nuotraukų išpakavimas ir sąrašas
│   ├── img_clip.py            # CLIP nuotraukų embedding'ai ir zero-shot balai
│   ├── img_colors.py          # K-means spalvų požymiai (savas)
│   ├── simple_tokenizer.py    # OpenAI CLIP tokenizeris (MIT licencija)
│   ├── train.py               # medžių ir kt. modeliai: 5-fold CV, galutinis apmokymas
│   ├── tune.py                # Optuna (LightGBM)
│   ├── nn.py                  # neuroniniai tinklai (PyTorch)
│   ├── ensemble.py            # ansamblis
│   ├── clip/                  # CLIP ONNX modeliai + tokenizerio žodynas
│   └── trained/               # apmokyti galutiniai modeliai (.joblib, ne git'e)
│
├── data/
│   ├── raw/                   # properties.csv, descriptions.tar.gz, readme.txt (images.tar.gz — ne git'e)
│   └── processed/             # base.parquet, CLIP ir spalvų požymiai, nn/ (nuotraukų vektoriai tinklams)
│
├── analysis/                  # duomenų ir rezultatų analizė
│   ├── EDA.md, RESULTS.md     # ataskaitos su grafikais
│   ├── eda.py, results_analysis.py, style.py
│   └── figures/               # 18 grafikų (PNG)
│
├── reports/                   # MAIN rezultatai: results.csv, ensemble.json, Optuna
├── experiments/               # ankstesnės versijos v1, v2 (rezultatai) — žr. experiments/README.md
│
├── backend/                   # FastAPI servisas (kuriamas)
└── frontend/                  # vartotojo sąsaja (kuriama)
```

## Paleidimas

```bash
git clone <repo-url> && cd <repo>
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python run_all.py --skip-images        # naudoja repozitorijoje esančius nuotraukų požymius (~1 val. su CPU)
# arba
python run_all.py                      # viskas nuo nulio, įskaitant 2,7 GB nuotraukų apdorojimą
```

PyTorch be ~2 GB CUDA bibliotekų (jei nėra NVIDIA GPU):
`pip install torch --index-url https://download.pytorch.org/whl/cpu` prieš `pip install -r requirements.txt`.

Atskiri žingsniai:

```bash
python models/prepare.py                              # duomenų valymas ir požymiai
python models/train.py --list                         # visi eksperimentai
python models/train.py --exp lgb_seeds cat_sel        # 5-fold CV
python models/nn.py --exp nn_img                      # neuroninis tinklas, 5-fold CV
python models/train.py --final --exp lgb_seeds        # apmokyti ant viso train, prognozuoti test
python models/ensemble.py lgb_seeds cat_sel nn_img    # ansamblis
python analysis/eda.py                             # duomenų analizės grafikai
python analysis/results_analysis.py                # rezultatų grafikai
```

Repozitorijoje jau yra duomenų rinkinio lentelė ir aprašymai (`data/raw/`) bei apskaičiuoti
nuotraukų požymiai (`data/processed/`), todėl modeliams treniruoti **nieko parsisiųsti nereikia**.
Nuotraukos (`images.tar.gz`, 2,7 GB) ir CLIP ONNX modeliai į GitHub netelpa (failo limitas 100 MB) —
jų reikia tik norint perskaičiuoti nuotraukų požymius; `run_all.py` juos parsisiunčia automatiškai.

### Galingesnei įrangai (GPU, daugiau branduolių)

| Kintamasis | Reikšmė | Ką daro |
|---|---|---|
| `N_JOBS` | pvz. `16` | gijų skaičius (pagal nutylėjimą — visi branduoliai) |
| `USE_GPU` | `1` | CatBoost / XGBoost / neuroniniai tinklai ant GPU, CLIP per `onnxruntime-gpu` |
| `MAX_IMGS` | pvz. `24` | kiek nuotraukų objektui naudoja CLIP (numatyta 16) |
| `IMG_ROOT` | kelias | kur išpakuotos nuotraukos (numatyta `data/raw/images`) |

```bash
# Windows (cmd)
set USE_GPU=1 && set MAX_IMGS=24 && python run_all.py
# Linux / macOS
USE_GPU=1 MAX_IMGS=24 python run_all.py
```

GPU atveju vietoj `onnxruntime` įdiekite `onnxruntime-gpu`. Pakeitus `MAX_IMGS`, ištrinkite
`data/processed/clip_parts/` ir `clip_scores.parquet`, kad CLIP būtų perskaičiuotas.

### Paleidimas su Docker

Reikia tik [Docker Desktop](https://www.docker.com/products/docker-desktop/) — Python ir bibliotekų
diegti nereikia. Visos komandos vykdomos projekto šakniniame aplanke.

**1) Sukurti image** (vieną kartą, ~3–5 min):

```bash
docker build -t nt-kainos .
```

**2) Paleisti treniravimą.** Projekto aplankas prijungiamas kaip volume (`-v`), todėl rezultatai
(`reports/`, `models/`, `data/processed/preds/`) atsiranda jūsų kompiuteryje.

| Terminalas | Komanda |
|---|---|
| PowerShell | `docker run --rm -v "${PWD}:/app" nt-kainos` |
| Windows cmd | `docker run --rm -v "%cd%:/app" nt-kainos` |
| Linux / macOS | `docker run --rm -v "$(pwd):/app" nt-kainos` |

Numatyta komanda — `python run_all.py --skip-images` (treniravimas su jau apskaičiuotais nuotraukų
požymiais, ~1 val. su CPU). Rezultatai: `reports/`, `analysis/EDA.md`, `analysis/RESULTS.md`.

**Kitos komandos** (pridedamos image pavadinimo gale; pavyzdžiai PowerShell):

```powershell
# visas pipeline su nuotraukomis (parsisiųs 2,7 GB ir CLIP modelius, jei jų nėra)
docker run --rm -v "${PWD}:/app" nt-kainos python run_all.py

# vienas eksperimentas / eksperimentų sąrašas
docker run --rm -v "${PWD}:/app" nt-kainos python models/train.py --exp lgb_full
docker run --rm -v "${PWD}:/app" nt-kainos python models/train.py --list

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
| 1. Duomenys | `models/download_data.py` | trūkstami `data/raw/*` failai, CLIP ONNX modeliai |
| 2. Valymas, požymiai, fold'ai | `models/prepare.py` (+ `models/geo.py`) | `data/processed/base.parquet` |
| 3. Nuotraukų indeksas | `models/images_index.py` | išpakuoja `data/raw/images.tar.gz` → `data/raw/images/` |
| 4. CLIP | `models/img_clip.py`, `--finalize` | `clip_scores.parquet`, `clip_mean_emb.npy`, `clip_parts/` |
| 5. Spalvos (K-means, savas) | `models/img_colors.py` | `colors.parquet` |
| 6. Hiperparametrai (Optuna) | `models/tune.py` | `reports/best_params_lgb.json` |
| 7. Medžių ir kt. modeliai (5-fold CV) | `models/train.py --exp ...` | `reports/results.csv` |
| 8. Neuroniniai tinklai (5-fold CV) | `models/nn.py --exp ...` | `reports/results.csv` |
| 9. Galutiniai modeliai + test | `models/train.py --final ...`, `models/nn.py --final ...` | `models/trained/*.joblib`, test prognozės |
| 10. Ansamblis | `models/ensemble.py` | `reports/ensemble.json` |
| 11. Analizė | `analysis/eda.py`, `analysis/results_analysis.py` | `analysis/EDA.md`, `analysis/RESULTS.md`, `analysis/figures/` |

Visi žingsniai **tęsiami po nutrūkimo** (išsaugomi tarpiniai rezultatai).
Eksperimentų sąrašas: `python models/train.py --list`. Optuna iš naujo: `python run_all.py --tune`.
Jei `torch` neįdiegtas, `run_all.py` neuroninius tinklus praleidžia ir ansamblį sudaro tik iš medžių modelių.

## Kas testuojama

`run_all.py` lygina skirtingus **modelius**, **požymių kombinacijas** ir **mokymo variantus**, o pabaigoje
geriausius modelius sujungia į **ansamblį**. Visi eksperimentai naudoja tuos pačius 5 fold'us,
todėl rezultatai tiesiogiai palyginami.

**1. Kryžminė validacija — 29 eksperimentai**

*a) Skirtingi modeliai:*

| Modelis | Eksperimentai |
|---|---|
| Naivus (vietovės kaina už m² × plotas) | `naive_ppm2` |
| Ridge (tiesinė regresija) | `ridge_tab` |
| Random Forest | `rf_tab` |
| KNN regresija (savas įgyvendinimas) | `knn_reg` |
| LightGBM | `lgb_*` (17 variantų) |
| CatBoost | `cat_full`, `cat_sel`, `cat_q` |
| XGBoost | `xgb_full` |
| MLP (scikit-learn) | `mlp_full` |
| Neuroniniai tinklai (PyTorch) | `nn_mlp`, `nn_huber`, `nn_img`, `nn_multi` |

*b) Požymių kombinacijos (ablacija)* — tas pats LightGBM, kiekvienas žingsnis prideda po vieną
požymių grupę, kad matytųsi jos indėlis:

`lgb_basic` → `lgb_feat` (+`features` žymos) → `lgb_loc` (+vieta) → `lgb_text` (+regex iš aprašymų) →
`lgb_tfidf` (+TF-IDF) → `lgb_geo` (+geografija) → `lgb_knn` (+KNN comps) → `lgb_colors` (+spalvos) →
`lgb_clip` (+CLIP balai ir kambarių tipai) → `lgb_full` (+CLIP embedding'ai) → `lgb_clean` (+triukšmo valymas)
→ `lgb_sel` (be KNN ir spalvų, kurie ablacijoje nepadėjo)

*c) Mokymo variantai:* `lgb_tuned` (Optuna parametrai), `lgb_q` / `lgb_sel_q` / `cat_q` (kvantilinė
nuostolių funkcija, α = 0,45 — MAPE baudžia per dideles prognozes labiau), `lgb_seeds` (3 seed'ų vidurkis).

*d) Neuroniniai tinklai* (`models/nn.py`, PyTorch, 3 seed'ų vidurkis kiekvienam fold'ui):

| Tinklas | Architektūra | Nuostoliai |
|---|---|---|
| `nn_mlp` | lentelės požymiai (QuantileTransformer) + kategorijų embedding'ai (vietovė, tipas, savivaldybė …) → MLP 512-256-128 su BatchNorm, SiLU, Dropout | **tiesiogiai MAPE** |
| `nn_huber` | tas pats | Huber (log skalėje) |
| `nn_img` | lentelės šaka + **nuotraukų šaka su dėmesio (gated attention) sujungimu**: tinklas pats išmoksta, kurios iš iki 16 nuotraukų CLIP embedding'ų svarbiausios | tiesiogiai MAPE |
| `nn_multi` | `nn_img` + teksto šaka per visą TF-IDF vektorių (60 000 požymių) | tiesiogiai MAPE |

Mokymas: AdamW, OneCycle mokymosi greitis, iki 200 epochų, early stopping pagal vidinį 10 % pjūvį iš
train dalies. Tinklai naudoja tuos pačius nuo fold'o priklausančius požymius kaip medžių modeliai.

**2. Galutinis apmokymas** — 15 modelių apmokomi ant viso train ir **vieną kartą** įvertinami
atidėtame test rinkinyje (n = 1 799).

**3. Ansamblis** (`models/ensemble.py`) — modelių prognozės sujungiamos svertiniu vidurkiu. Svoriai
(≥ 0, suma 1), bendras kainos daugiklis ir **atskiri daugikliai segmentams** (butai, namai, sklypai,
komercinės / kita) parenkami minimizuojant OOF MAPE (ne test!), tada rezultatas patikrinamas test rinkinyje.

**Rezultatų failai:** `reports/results.csv` — visi CV eksperimentai; `reports/ensemble.json` —
ansamblio svoriai, daugikliai, OOF ir test metrikos; `reports/optuna_lgb_trials.csv` — Optuna bandymai.

## Metodika

- **Tikslas:** `log(price)`; metrikos: MAPE (pagrindinė), MdAPE, MAE €, RMSE ir R² log skalėje.
- **Validacija:** 15 % atidėtas test rinkinys + 5 grupiniai fold'ai likusiai daliai.
  Dublikatai (ta pati vieta, plotai, kambariai ir ~kaina; 257 grupės) visada tame pačiame fold'e.
  Fold'ai skirstomi savu deterministiniu algoritmu, todėl sutampa nepriklausomai nuo pandas / scikit-learn versijų.
- **Be tikslo nutekėjimo:** vietovės target encoding, kaina už m², KNN kaimynų kaina, TF-IDF teksto
  modelis, PCA ir neuroninių tinklų normalizavimas skaičiuojami tik iš train dalies; train eilutėms —
  vidiniais (inner) fold'ais. TF-IDF žodynas ir SVD mokomi tik ant ne-test aprašymų (be kainos).

### Duomenų apdorojimas

- **Stulpelių poslinkio pataisa:** 1 711 objektų be „N Bedroom“ pavadinime (sklypai, komercinės patalpos,
  studijos) CSV faile turi pasislinkusius stulpelius (plotas įrašytas miegamųjų lauke). `prepare.py` juos atstato.
- **Pastato ir sklypo plotas atskirai:** sklypams ir žemei vienintelis skaičius yra *sklypo* plotas, o ne
  pastato (anksčiau 100 000 m² kaimo žemė modeliui atrodė kaip milžiniška vila). Kaina už m² skaičiuojama
  nuo tinkamo ploto; trūkstami plotai užpildomi iš aprašymo teksto. Sklypų MAPE: 59 % → 56 %.
- **Verslo / nuomos teisės pardavimai:** restoranai, barai ir pan. už 45–90 tūkst. € dažnai yra verslo
  perleidimas, ne nekilnojamasis turtas — atpažįstama iš teksto („leasehold“, „transfer of business“, „traspaso“).
- **Vietovės statistikos:** be vidurkio — kainų kvartiliai ir sklaida vietovėje, objekto rūšis × savivaldybė.
- **Triukšmo valymas:** 18 akivaizdžiai neįtikėtinų įrašų (pvz. gyvenamasis objektas už < 30 000 € arba
  kaina už m² < 250 €) pašalinami **tik iš mokymo** — test rinkinys nekeičiamas.

### Požymiai

| Grupė | Aprašymas |
|---|---|
| Bazė | miegamieji, vonios, pastato / sklypo plotas (log), santykiai, objekto tipas iš pavadinimo, žemės žymė |
| `features` | 145 žymų multi-hot („Private Pool“, „Sea Views“, …) |
| Vieta | OOF target encoding, kaina už m², kainų kvartiliai ir sklaida vietovėje, tipas × regionas, rūšis × savivaldybė |
| Tekstas (regex) | 30 žymių iš aprašymų (sea view, frontline, renovated, bank repossession, leasehold, rustic, buildable …) ir skaičiai: sklypo / pastato / terasos plotas, atstumas iki paplūdimio, statybos metai |
| Tekstas (TF-IDF) | 1–2 gramų TF-IDF → Ridge modelio OOF prognozė + 32 SVD komponentės |
| Geografija | vietovė → savivaldybė (GeoNames, be interneto); koordinatės, atstumai iki Marbeljos, Malagos ir pakrantės (savivaldybės lygiu) |
| KNN comps | savas brute-force KNN: 10 panašiausių objektų kainos (vidurkis, mediana, sklaida) |
| Spalvos | savas K-means (K=5) → HSV dalys: mėlyna, žalia, balta, tamsi, šilta; šviesumas, kontrastas |
| CLIP balai | ViT-B/32 zero-shot (28 užklausos): baseinas, jūros vaizdas, moderni / sena virtuvė … (max ir mean per iki 16 nuotraukų) |
| CLIP kambariai | kiekviena nuotrauka priskiriama tipui (fasadas, svetainė, virtuvė, vonia, baseinas, planas …); tipų dalys ir kokybė tik atitinkamo tipo nuotraukose (pvz. virtuvės modernumas) |
| CLIP embedding'ai | medžiams — objekto nuotraukų vidurkis (PCA 24); tinklams — visi iki 16 nuotraukų vektorių |

## Rezultatai (5-fold CV, n = 10 223)

| Eksperimentas | MAPE % | MdAPE % | R² (log) |
|---|---|---|---|
| Naivus: vietovės kaina už m² × plotas | 58,01 | 32,07 | 0,553 |
| KNN regresija (savas) | 44,41 | 29,80 | 0,701 |
| MLP (scikit-learn) | 41,60 | 27,98 | 0,750 |
| Ridge | 36,08 | 23,41 | 0,778 |
| Random Forest — lentelė | 32,44 | 21,44 | 0,820 |
| *Ablacija (LightGBM):* | | | |
| tik bazė | 35,69 | 24,61 | 0,792 |
| + `features` žymos | 29,35 | 19,88 | 0,846 |
| + vietos kodavimas | 28,58 | 19,47 | 0,852 |
| + aprašymų regex | 27,96 | 19,18 | 0,858 |
| + TF-IDF | 27,09 | 18,56 | 0,866 |
| + geografija | 26,83 | 18,15 | 0,868 |
| + KNN comps | 27,08 | 18,40 | 0,866 |
| + spalvos | 27,17 | 18,39 | 0,866 |
| + CLIP balai ir kambariai | 26,29 | 17,65 | 0,872 |
| + CLIP embedding'ai (`lgb_full`) | 25,93 | 17,59 | 0,876 |
| + triukšmo valymas | 25,97 | 17,56 | 0,875 |
| be KNN ir spalvų (`lgb_sel`) | 25,88 | 17,41 | 0,876 |
| *Mokymo variantai:* | | | |
| Optuna parametrai (`lgb_tuned`) | 25,76 | 17,26 | 0,876 |
| kvantilinė α = 0,45 (`lgb_q`) | 25,71 | 17,59 | 0,859 |
| 3 seed'ų vidurkis (`lgb_seeds`) | 25,41 | 17,17 | 0,878 |
| CatBoost (`cat_sel`) | 25,72 | 17,37 | 0,877 |
| XGBoost (`xgb_full`) | 26,40 | 17,61 | 0,871 |
| *Neuroniniai tinklai:* | | | |
| `nn_multi` (lentelė + nuotraukos + tekstas) | 25,27 | 18,89 | 0,788 |
| `nn_huber` (Huber nuostoliai) | 24,75 | 18,66 | 0,828 |
| `nn_mlp` (MAPE nuostoliai) | 24,68 | 18,15 | 0,812 |
| **`nn_img` (lentelė + nuotraukų dėmesys)** | **24,31** | 18,30 | 0,808 |

**Pastebėjimai.**
- Daugiausia davė `features` žymos (−6,3 p. p.), aprašymų tekstas (−1,5), CLIP nuotraukų požymiai (−0,9)
  ir geografija (−0,3). KNN comps ir spalvų požymiai pagerinimo nedavė — jų informaciją jau dengia vietos
  kodavimas ir CLIP. Patobulintas duomenų apdorojimas (`lgb_sel`) 26,13 → 25,88.
- **Neuroniniai tinklai — geriausi atskiri modeliai pagal MAPE**, nes jie mokomi tiesiogiai minimizuoti
  MAPE (medžių modeliai mokomi pagal log-paklaidą). Už tai mokama mažesniu R²: tinklai sąmoningai prognozuoja
  šiek tiek žemiau. Su Huber nuostoliais R² aukštesnis, MAPE beveik toks pat.
- Nuotraukų dėmesio šaka padeda (`nn_mlp` 24,68 → `nn_img` 24,31), bet **teksto šaka per visą TF-IDF
  vektorių kenkia** (`nn_multi` 25,27): 60 000 įėjimų su ~8 000 objektų — persimokymas. Tekstą geriau
  paduoti suspaustą (SVD + Ridge prognozė), kaip lentelės šakoje.
- Optuna (30 bandymų, derinta 3 fold'uose) visuose 5 fold'uose pagerino tik nežymiai (25,97 → 25,76).

### Atidėtas test rinkinys (n = 1 799)

| Modelis | MAPE % | MdAPE % | R² (log) |
|---|---|---|---|
| KNN regresija (savas) | 45,23 | 28,68 | 0,723 |
| Random Forest — lentelė | 32,99 | 21,49 | 0,833 |
| XGBoost | 26,98 | 17,31 | 0,879 |
| CatBoost (`cat_sel`) | 26,05 | 17,19 | 0,884 |
| LightGBM (`lgb_seeds`) | 25,74 | 16,95 | 0,886 |
| NN `nn_multi` | 25,20 | 18,04 | 0,813 |
| NN `nn_img` | 24,31 | 17,41 | 0,854 |
| NN `nn_mlp` | 24,08 | 17,33 | 0,837 |
| Ansamblis — tik medžių modeliai | 23,44 | 16,93 | 0,873 |
| **Ansamblis — medžiai + neuroniniai tinklai** | **22,81** | **16,03** | 0,872 |

Galutinio ansamblio svoriai (pagal OOF MAPE): `lgb_seeds` 0,22, `nn_huber` 0,18, `nn_img` 0,17,
`cat_sel` 0,15, `nn_multi` 0,13, `xgb_full` 0,06, `cat_full` 0,05, `nn_mlp` 0,03 (kiti ≈ 0) —
neuroniniai tinklai sudaro ~52 % svorio. Segmentų daugikliai: butai ×0,97, namai ×0,97, sklypai ×0,88,
komercinės / kita ×0,84 (mažesni nei vien medžių ansamblyje, nes MAPE-tinklai jau prognozuoja žemiau).
Nors `nn_multi` atskirai silpniausias iš tinklų, ansamblyje jis gauna nemažą svorį — jo klaidos kitokios.

**MAPE test rinkinyje pagal segmentą:** butai 17,0 % (n = 855), namai 21,6 % (702), sklypai 43,5 % (120),
komercinės / kita 50,5 % (122). Didžiąją dalį vidutinės paklaidos sudaro sklypai ir komercinės patalpos,
kurių kaina mažai priklauso nuo turimų požymių.

## Analizė ir grafikai

- **[analysis/EDA.md](../../analysis/EDA.md)** — duomenų analizė: 10 grafikų ir pagrindinės išvados.
- **[analysis/RESULTS.md](RESULTS.md)** — rezultatų analizė: 8 grafikai.

![](figures/res_02_modeliu_palyginimas.png)

![](figures/res_01_ablacija.png)

## Ankstesnės versijos

| Versija | Ansamblio test MAPE | Aprašymas |
|---|---|---|
| [v1 bazinis](../v1_bazinis/) | 26,00 % | lentelė, regex tekstas, KNN, spalvos, CLIP (8 nuotr.) |
| [v2 tekstas, geo, Optuna](../v2_tekstas_geo_optuna/) | 23,78 % | + TF-IDF, geografija, CLIP 16 nuotr. ir kambariai, Optuna, segmentų daugikliai |
| **v3 main** | **22,81 %** | + plotų semantika, verslo / žemės žymės, **neuroniniai tinklai** |

Plačiau — [experiments/README.md](../README.md).

## Šaltiniai

- Fernandez de la Camara, R., & Tagarro Marti, J. M. (2024). *Real Estate Southern Spain 2024* [Data set].
  Zenodo. https://doi.org/10.5281/zenodo.10962212 (CC BY-NC-SA 4.0)
- Ilse, Tomczak, Welling (2018). *Attention-based Deep Multiple Instance Learning* — dėmesio sujungimas per nuotraukas.
- GeoNames (cities1000), per Python paketą `reverse_geocoder` — CC BY 4.0.
- Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision* (CLIP).
  ONNX eksportas: Qdrant/clip-ViT-B-32-vision, Qdrant/clip-ViT-B-32-text (HuggingFace).

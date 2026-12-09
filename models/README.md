# Modelis: kodas, svoriai, prognozė

```
models/
├── config.py              # keliai, SEED, N_JOBS, USE_GPU
├── download_data.py       # duomenų ir CLIP ONNX modelių parsisiuntimas
├── prepare.py             # valymas, eilutės požymiai, fold'ai → data/processed/base.parquet, feature_tags.json
├── geo.py                 # vietovė → savivaldybė → koordinatės (GeoNames)
├── images_index.py        # nuotraukų išpakavimas ir sąrašas
├── img_clip.py            # CLIP: nuotraukų embedding'ai, zero-shot objektai, kambarių tipai ir kokybė
├── img_colors.py          # spalvų paletė (savas K-means, K = 5)
├── simple_tokenizer.py    # OpenAI CLIP tokenizeris (MIT licencija)
├── features.py            # tinklo įvesties lentelė: vietovių kodavimai (be nutekėjimo), TF-IDF → SVD, normalizavimas
├── nn.py                  # neuroninis tinklas: architektūra, 5-fold CV, galutinis mokymas, svorių išsaugojimas
├── predict.py             # prognozė naujam objektui (Predictor klasė + komandinė eilutė)
├── clip/                  # CLIP ViT-B/32 (ONNX): clip_vision.onnx, clip_text.onnx (ne git'e), BPE žodynas
└── main/                  # ★ APMOKYTAS PAGRINDINIS MODELIS (git'e, ~17 MB)
    ├── nn_main.pt         # tinklo svoriai (3 seed'ai) + normalizavimas + architektūros parametrai
    ├── state.joblib       # mokymo eilučių vietovių statistikos, TF-IDF + SVD, `features` žodynas,
    │                      # CLIP užklausų embedding'ai (prognozei nereikia teksto CLIP modelio)
    └── manifest.json      # test metrikos, hiperparametrai, bibliotekų versijos
```

## Mokymas

```bash
python models/nn.py --final      # apmoko ant viso train, įvertina test, IŠSAUGO → models/main/
python models/nn.py              # 5-fold CV → reports/results.csv (svoriai neišsaugomi)
python models/nn.py --final --exp nn_main nn_be_nuotrauku   # + palyginimas be nuotraukų
```

Prieš tai turi būti `data/processed/` failai (repozitorijoje jau yra; perkūrimas — `python run_all.py`).
GPU: `USE_GPU=1`. Mokymas ant 2 CPU branduolių — ~6 min (`--final`), ~30 min (CV).

## Prognozė (inference)

```python
import sys; sys.path.insert(0, "models")
from predict import Predictor

model = Predictor()                     # įkelia models/main/ (~3 s), daryti vieną kartą
r = model.predict_one({
    "location": "Nueva Andalucía, Costa del Sol",
    "title": "3 Bedroom Apartment",
    "bedrooms": 3, "bathrooms": 2, "indoor": 135, "outdoor": 40,
    "features": ["Private Terrace", "Communal Pool", "Sea Views"],
    "description": "Spacious apartment with panoramic sea views ...",
}, images=["foto1.jpg", "foto2.jpg"])   # neprivaloma; naudojamos pirmos 16
print(r["price"], r["price_low"], r["price_high"])
```

```bash
python models/predict.py --json examples/objektas.json
python models/predict.py --json examples/objektas.json --images a.jpg b.jpg c.jpg --details
```

| Laukas | Privalomas | Pastaba |
|---|---|---|
| `location` | taip | „Vietovė, Regionas“ kaip duomenų rinkinyje, pvz. `"Estepona, Costa del Sol"` (nežinoma vietovė irgi veikia — naudojamas regiono vidurkis) |
| `title` | taip | `"N Bedroom <tipas>"` (`"4 Bedroom Detached Villa"`) arba be miegamųjų (`"Plot"`, `"Commercial Property"`) |
| `bedrooms`, `bathrooms` | ne | skaičiai |
| `indoor`, `outdoor` | ne | pastato ir sklypo / terasos plotas, m² |
| `features` | ne | sąrašas arba `"a\|b\|c"` |
| `description` | ne | anglų kalba |
| `images` | ne | failų keliai (reikia `models/clip/clip_vision.onnx`) arba `{"emb": (n, 512), "colors": {...}}` |

Rezultatas: `price` (€), `price_low` / `price_high` (± test MAPE), `type`, `log_price` ir `image_features`
(iš nuotraukų išgauti požymiai: CLIP objektai `clip_*`, kambariai `room_*`, spalvos `col_*`).
`predict()` priima sąrašą objektų (greičiau nei po vieną). Prognozė nepriklauso nuo to, kiek objektų paduodama kartu.

**Patikrinta:** visi 1 799 test objektai, perduoti per `Predictor` iš neapdoroto CSV, duoda tas pačias prognozes
kaip mokymo metu (MAPE 24,15 %, skirtumas log skalėje < 5·10⁻⁴); nuotraukos iš failų per ONNX + K-means
atkuria išsaugotus embedding'us ir spalvas.

Backend'ui (FastAPI): `Predictor()` sukurti vieną kartą paleidžiant servisą, endpoint'e kviesti `predict_one`.

# Backend (FastAPI)

Servisas, kuris įkelia pagrindinį modelį (`models/predict.py` → `Predictor`, svoriai `models/main/`) vieną kartą,
apskaičiuoja gyvą atidėto test rinkinio statistiką (1 799 objektai su išsaugotais nuotraukų embedding'ais —
MAPE sutampa su `reports/results.csv`: 24,15 %) ir pateikia sukompiliuotą frontend'ą (`frontend/dist`).

```bash
./serve.sh                                             # iš projekto šaknies (viskas kartu)
.venv/bin/uvicorn backend.app.main:app --port 8000     # tik serveris
.venv/bin/python -m pytest backend/tests               # testai
```

API dokumentacija (OpenAPI): `http://127.0.0.1:8000/api/docs`.

| Endpoint | Ką grąžina |
|---|---|
| `GET /api/health` | būsena (`ok` / `loading`) |
| `GET /api/models`, `/api/models/{id}` | modelių katalogas (NN su nuotraukomis, NN be nuotraukų, RF atskaitai): test / CV metrikos, segmentai, reitingas |
| `GET /api/stats` | gyva test statistika kiekvienam įkeltam tinklui (`models.nn_main`, `models.nn_be_nuotrauku`): metrikos, segmentai, dešimtadaliai, histograma, taškai; `photos_better_share` |
| `GET /api/options` | vietovės, objektų tipai, `features` žymos formai, `available_models` — kurie modeliai gali prognozuoti |
| `GET /api/challenge/round?segment=` | atsitiktinis test objektas **be kainos** (testui) |
| `GET /api/test-properties/{ref}` | test objektas su tikra kaina ir prognozėmis |
| `POST /api/predict?model=` | prognozė + paaiškinimas (žymų įtaka, kaina pagal plotą). `model` — modelio id; jei jo svorių nėra `models/<id>/` (`nn_main.pt` + `state.joblib`, kaip `models/main/`), naudojamas pagrindinis ir grąžinama `fallback: true` |
| `POST /api/predict/images` | tas pats su nuotraukomis (multipart: `data` JSON + `images`); reikia `models/clip/clip_vision.onnx` |
| `POST /api/predict/batch` | iki 64 objektų vienu kartu |

Nustatymai (aplinkos kintamieji): `NT_CORS_ORIGINS` (pvz. `http://localhost:5173`), `NT_STATIC_DIR`,
`NT_MAX_IMAGES` (16), `NT_MAX_IMAGE_MB` (10), `NT_MAX_BATCH` (64), `NT_LOG_LEVEL`.
`./serve.sh`: `HOST`, `PORT`, `WORKERS`, `NO_BROWSER=1`, `SKIP_BUILD=1`.

Nuotraukų įkėlimas prognozei įjungiamas automatiškai, kai yra CLIP modelis:
`python models/download_data.py --clip` (Docker vaizde jau įdėtas).

For AI stuff....

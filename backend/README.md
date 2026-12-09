# Backend (FastAPI)

Šis aplankas paliktas tuščias — čia bus FastAPI servisas, teikiantis kainos prognozes.

Modelis jau paruoštas naudoti: `models/predict.py` → `Predictor` (svoriai `models/main/`).
`Predictor()` sukurti vieną kartą paleidžiant servisą, užklausoje kviesti `predict_one(objektas, nuotraukos)`.
Įvesties laukai ir pavyzdys — [`models/README.md`](../models/README.md#prognozė-inference),
[`examples/objektas.json`](../examples/objektas.json).

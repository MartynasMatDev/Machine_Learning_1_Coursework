# Eksperimentai ir ankstesnės versijos

Visi ankstesni modeliai, jų kodas, rezultatai ir analizė. **Pagrindinis (main) modelis** — vienas neuroninis
tinklas: kodas `models/`, svoriai `models/main/`, rezultatai `reports/results.csv`, analizė `analysis/RESULTS.md`.

| Versija | Data | Modelis | Kas pridėta | Test MAPE |
|---|---|---|---|---|
| Kita grupė | — | Random Forest + ~5 nuotraukų požymiai kaip daugiklis | — | ~30 % |
| [v1 bazinis](v1_bazinis/) | 2026-12-07–08 | LightGBM / CatBoost / KNN ansamblis | lentelė, `features` žymos, vietos kodavimas, regex iš aprašymų, KNN, K-means spalvos, CLIP (8 nuotr.) | 26,00 % |
| [v2 tekstas, geo, Optuna](v2_tekstas_geo_optuna/) | 2026-12-08 | medžių modelių ansamblis | TF-IDF, geografija, CLIP 16 nuotr. + kambarių tipai, triukšmo valymas, Optuna, kvantiliniai nuostoliai, segmentų daugikliai | 23,78 % |
| [v3 ansamblis](v3_ansamblis/) | 2026-12-09 | 10 modelių ansamblis: LightGBM, CatBoost, XGBoost, KNN + 4 neuroniniai tinklai | plotų semantika, verslo / žemės žymės, vietovės kvartiliai, neuroniniai tinklai; 29 CV eksperimentai, ablacija | 22,81 % |
| **main** | 2026-12-09 | **vienas daugiamodalis neuroninis tinklas** | tik tinklas: lentelė + aprašymas + nuotraukų objektai / kambariai / spalvos + dėmesio šaka per nuotraukas; išsaugoti svoriai ir `predict.py` | **24,15 %** |

Visos versijos vertintos tame pačiame atidėtame test rinkinyje (1 799 objektai).

## Aplanko turinys

```
experiments/
├── v1_bazinis/                  README, results.csv, ensemble.json, preds/ (ne git'e), models/ (ne git'e)
├── v2_tekstas_geo_optuna/       README, results.csv, ensemble.json, preds/ (ne git'e)
└── v3_ansamblis/
    ├── README.md                # buvęs pagrindinis README: visi 29 eksperimentai, ablacija, ansamblis
    ├── RESULTS.md, figures/     # rezultatų analizė (8 grafikai) ir ansamblio schema
    ├── code/                    # train.py, tune.py, ensemble.py, nn.py, run_all.py, results_analysis.py
    ├── results.csv              # 29 CV eksperimentų rezultatai
    ├── ensemble.json            # ansamblio svoriai, segmentų daugikliai, OOF ir test metrikos
    ├── best_params_lgb.json, optuna_lgb_trials.csv
    ├── models/                  # apmokyti medžių modeliai .joblib (ne git'e, 236 MB)
    └── preds/                   # OOF ir test prognozės (ne git'e)
```

v1 naudojo scikit-learn `GroupKFold` fold'us, nuo v2 — savą deterministinį skirstymą, todėl v1 ir vėlesnių
versijų **CV** skaičiai nėra visiškai palyginami (test — palyginami).

# Ankstesnės modelio versijos

Projektas tobulintas trimis etapais. **Pagrindinis (main) modelis — v3**: jo kodas yra `models/`, rezultatai
`reports/`, apmokyti modeliai `models/trained/`. Šiame aplanke laikomi **ankstesnių versijų rezultatai**
palyginimui ir ataskaitai.

| Versija | Data | Kas pridėta | Geriausias atskiras modelis (test MAPE) | Ansamblis (test MAPE) |
|---|---|---|---|---|
| Kita grupė | — | Random Forest + ~5 nuotraukų požymiai kaip daugiklis | — | ~30 % |
| [v1 bazinis](v1_bazinis/) | 2026-12-07–08 | lentelė, `features` žymos, vietos kodavimas, regex iš aprašymų, KNN, K-means spalvos, CLIP (8 nuotr.) | LightGBM 27,96 % | **26,00 %** |
| [v2 tekstas, geo, Optuna](v2_tekstas_geo_optuna/) | 2026-12-08 | TF-IDF, geografija, CLIP 16 nuotr. + kambarių tipai, triukšmo valymas, Optuna, kvantiliniai nuostoliai, seed'ai, segmentų daugikliai | LightGBM 3 seed'ai 26,28 % | **23,78 %** |
| **v3 main** (`reports/`) | 2026-12-09 | pastato / sklypo plotai atskirai, verslo perleidimo ir žemės žymės iš teksto, vietovės kvartiliai; **neuroniniai tinklai** (PyTorch) | NN MLP 24,08 % | **22,81 %** |

Visos versijos vertintos tame pačiame atidėtame test rinkinyje (1 799 objektai).
v1 naudojo scikit-learn `GroupKFold` fold'us; nuo v2 — savą deterministinį skirstymą, todėl v1 ir v2/v3
**CV** skaičiai nėra visiškai palyginami (test — palyginami).

## Aplanko turinys

```
experiments/
├── v1_bazinis/
│   ├── README.md
│   ├── results.csv               # CV rezultatai (15 eksperimentų)
│   ├── results_2026-12-07.csv    # pirmo paleidimo CV rezultatai
│   ├── ensemble.json             # ansamblio svoriai ir metrikos
│   ├── preds/, preds_2026-12-07/ # OOF / test prognozės (ne git'e)
│   └── models/                   # tos versijos modelis (ne git'e)
└── v2_tekstas_geo_optuna/
    ├── README.md
    ├── results.csv               # CV rezultatai (25 eksperimentai)
    ├── ensemble.json
    └── preds/                    # (ne git'e)
```

Ankstesnių versijų **kodas** atskirai nelaikomas — jis išsivystė į dabartinį `models/` (pakeitimų istorija — git).
Kiekvienos versijos README aprašo, kuo ji skyrėsi nuo dabartinės.

# v1 — bazinė versija (2026-12-07–08)

**Ansamblis: test MAPE 26,00 %** (MdAPE 19,15 %, R² log 0,864). Geriausias atskiras modelis — LightGBM su
visais požymiais: test MAPE 27,96 %, CV 27,75 %.

## Kas buvo

- **Duomenys:** stulpelių poslinkio pataisa (1 711 objektų be „N Bedroom“), dublikatų grupės, 15 % test rinkinys,
  5-fold `GroupKFold` (scikit-learn).
- **Požymiai:** bazė (kambariai, plotai, santykiai, tipas), 145 `features` žymos, vietovės target encoding ir kaina
  už m², 11 regex žymių iš aprašymų, KNN palyginami objektai (savas KNN), K-means spalvos (savas, iš KNN kursinio),
  CLIP ViT-B/32 zero-shot balai (22 užklausos) ir embedding'ų PCA — **8 nuotraukos** objektui.
- **Modeliai:** naivus, Ridge, Random Forest, KNN regresija, LightGBM (8 ablacijos variantai), CatBoost, XGBoost,
  MLP (scikit-learn).
- **Ansamblis:** LightGBM 0,55 + CatBoost 0,44 + KNN 0,01 (XGBoost 0) ir bendras daugiklis ×0,902.

## CV rezultatai (MAPE %)

| Eksperimentas | MAPE | | Eksperimentas | MAPE |
|---|---|---|---|---|
| naivus | 58,49 | | `lgb_loc` (+vieta) | 28,37 |
| KNN | 45,23 | | `lgb_text` (+regex) | 28,01 |
| MLP (sklearn) | 47,67 | | `lgb_knn` | 28,44 |
| Ridge | 38,27 | | `lgb_colors` | 28,86 |
| Random Forest | 32,27 | | `lgb_clip` | 27,81 |
| `lgb_basic` | 35,57 | | **`lgb_full`** | **27,75** |
| `lgb_feat` | 28,89 | | CatBoost / XGBoost | 28,01 / 28,92 |

## Kuo skiriasi nuo dabartinės (v3)

Nebuvo TF-IDF, geografijos, kambarių tipų iš nuotraukų, pastato / sklypo plotų atskyrimo, segmentų daugiklių
ir neuroninių tinklų; fold'ai priklausė nuo scikit-learn versijos.

Failai: `results.csv` (CV), `results_2026-12-07.csv` (pirmas paleidimas), `ensemble.json`.

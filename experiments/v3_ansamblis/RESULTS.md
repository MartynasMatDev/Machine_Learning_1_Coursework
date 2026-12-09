# Rezultatų analizė

Sugeneruota `python analysis/results_analysis.py`. Pagrindinis (main) modelis — **medžių modelių ir
neuroninių tinklų ansamblis** su segmentų daugikliais (`models/ensemble.py`, `reports/ensemble.json`).

## Santrauka

| Rodiklis | Reikšmė |
|---|---|
| Test MAPE (n = 1 799) | **22,81 %** |
| Test MdAPE | 16,03 % |
| Test R² (log) | 0,872 |
| OOF MAPE (n = 10 223) | 22,48 % |
| Prognozių su paklaida ≤ 10 % | 34 % |
| Prognozių su paklaida ≤ 20 % | 59 % |
| Geriausias atskiras modelis | NN MLP — 24,08 % |
| Neuroninių tinklų dalis ansamblyje | 52 % |

Ansamblio svoriai: `lgb_seeds` 0,22, `nn_huber` 0,18, `nn_img` 0,17, `cat_sel` 0,15, `nn_multi` 0,13, `xgb_full` 0,06, `cat_full` 0,05, `nn_mlp` 0,03.

**Pagal segmentą (test MAPE):** butai 17,0 % (n=855); namai 21,6 % (n=702); sklypai 43,5 % (n=120); komercinės / kita 50,5 % (n=122).
Pagal kainos lygį: pigiausių objektų (1-asis dešimtadalis) MAPE 34,9 %, vidutinės kainos — ~18,4 %
(žr. 6 pav.).

## Grafikai

**1. Ablacija** — kiek kiekviena požymių grupė pagerina LightGBM (5-fold CV).

![](figures/res_01_ablacija.png)

**2. Modelių palyginimas** test rinkinyje.

![](figures/res_02_modeliu_palyginimas.png)

**3. Ansamblio svoriai.**

![](figures/res_03_ansamblio_svoriai.png)

**4. Paklaida pagal segmentą** — ansamblis vs geriausias medžių modelis.

![](figures/res_04_mape_pagal_segmenta.png)

**5. Prognozė ir tikra kaina** (test).

![](figures/res_05_prognoze_vs_tikra.png)

**6. Paklaida pagal kainos lygį.**

![](figures/res_06_klaida_pagal_kaina.png)

**7. Svarbiausi požymiai** (LightGBM, gain).

![](figures/res_07_pozymiu_svarba.png)

**8. Versijų istorija** — žr. `experiments/`.

![](figures/res_08_versiju_istorija.png)

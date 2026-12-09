# Rezultatų analizė — neuroninis tinklas (main)

Sugeneruota `analysis/results_analysis.py`. Visi skaičiai — atidėtame test rinkinyje (1 799 objektai, modelis jų nematė), jei nenurodyta kitaip. Ankstesnių versijų (medžių ansamblių) analizė — [`experiments/`](../experiments/).

## Pagrindiniai skaičiai

| Modelis | CV MAPE | Test MAPE | Test MdAPE | Test R² (log) |
|---|---|---|---|---|
| **NN su nuotraukomis (main)** | 24,38 % | 24,15 % | 17,55 % | 0,845 |
| NN be nuotraukų | 25,24 % | 25,41 % | 18,47 % | 0,826 |

Prognozės, patenkančios į ±10 % nuo tikros kainos: **31 %**, į ±20 %: **56 %**.

## 1. Palyginimas su ankstesnėmis versijomis

![](figures/res_01_palyginimas.png)

| Versija | Test MAPE |
|---|---|
| Kita grupė (RF + 5 vaizdo pož.) | ~30,00 % |
| v1 medžių ansamblis | 26,00 % |
| v2 medžių ansamblis | 23,78 % |
| v3 medžiai + NN ansamblis | 22,81 % |
| NN be nuotraukų | 25,41 % |
| NN (main) | 24,15 % |

## 2. Paklaida pagal segmentą

![](figures/res_02_mape_pagal_segmenta.png)

| Segmentas | n | Be nuotraukų | Su nuotraukomis |
|---|---|---|---|
| butai | 855 | 19,2 % | 17,8 % |
| namai | 702 | 24,4 % | 23,3 % |
| sklypai | 120 | 45,1 % | 44,3 % |
| komercinės / kita | 122 | 55,8 % | 53,7 % |

## 3. Prognozė ir tikra kaina

![](figures/res_03_prognoze_vs_tikra.png)

## 4. Paklaida pagal kainos lygį

![](figures/res_04_klaida_pagal_kaina.png)

Pigiausiame dešimtadalyje MAPE 36,5 %, vidutinių kainų objektuose ~19,2 %.

## 5. Požymių grupių svarba

Permutacinė svarba: test rinkinyje sumaišoma viena požymių grupė (arba nuotraukų embedding'ai) ir matuojama, kiek padidėja MAPE (bazinis 24,15 %).

![](figures/res_05_grupiu_svarba.png)

| Grupė | MAPE padidėjimas |
|---|---|
| plotai, kambariai, tipas | +43,37 p. p. |
| vieta | +15,19 p. p. |
| features žymos | +14,08 p. p. |
| nuotraukų embedding'ai (dėmesio šaka) | +5,27 p. p. |
| aprašymas | +3,90 p. p. |
| nuotraukų objektai / kambariai | +1,52 p. p. |
| spalvų paletė | +0,19 p. p. |

## 6. Svarbiausi požymiai

![](figures/res_06_pozymiu_svarba.png)

## 7. Nuotraukų objektai ir spalvos, labiausiai lemiantys kainą

![](figures/res_07_nuotrauku_pozymiai.png)

| Požymis | MAPE padidėjimas |
|---|---|
| `clip_golf_mean` | +0,269 p. p. |
| `room_frac_bathroom` | +0,157 p. p. |
| `room_quality_top3` | +0,148 p. p. |
| `clip_luxury_living_mean` | +0,126 p. p. |
| `room_frac_kitchen` | +0,101 p. p. |
| `clip_modern_kitchen_max` | +0,091 p. p. |
| `clip_marble_bath_mean` | +0,087 p. p. |
| `clip_sea_view_max` | +0,083 p. p. |

Požymių pavadinimai: `clip_<objektas>_max/mean` — didžiausias / vidutinis CLIP panašumas į užklausą (pvz. *a photo of a private swimming pool*) per objekto nuotraukas; `room_frac_*` — kokia dalis nuotraukų yra to tipo kambarys; `room_q_*` — kambarių kokybė (modernu vs sena); `col_*` — K-means spalvų paletės dalys (mėlyna — jūra / baseinas, žalia — sodas, šviesumas, kontrastas).

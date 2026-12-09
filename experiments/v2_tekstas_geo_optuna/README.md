# v2 — tekstas, geografija, Optuna (2026-12-08)

**Ansamblis: test MAPE 23,78 %** (MdAPE 17,05 %, R² log 0,869). Geriausias atskiras modelis — LightGBM su 3
seed'ais: CV 25,63 %, test 26,28 %.

## Kas pridėta prie v1

- **Tekstas:** 16 naujų regex žymių ir skaičiai iš aprašymų (sklypo / pastato / terasos plotas, atstumas iki
  paplūdimio, statybos metai); TF-IDF (1–2 gramos) → Ridge OOF prognozė + 32 SVD komponentės. CV −1,2 p. p.
- **Geografija:** vietovė → savivaldybė (GeoNames), koordinatės, atstumai iki Marbeljos, Malagos, pakrantės. −0,3 p. p.
- **Nuotraukos:** 16 vietoj 8 nuotraukų; kambario tipo priskyrimas ir kokybė pagal tipą; 28 CLIP užklausos. ~−1 p. p.
- **Mokymas:** triukšmo valymas (tik train), Optuna (30 bandymų), kvantiliniai nuostoliai, 3 seed'ų vidurkis.
- **Ansamblis:** atskiri daugikliai segmentams (butai ×0,94, namai ×0,92, sklypai ×0,74, kita ×0,77).
- **Fold'ai:** savas deterministinis skirstymas (nepriklauso nuo bibliotekų versijų); pandas 3 suderinamumas.

Ansamblio svoriai: `lgb_seeds` 0,51, `cat_sel` 0,22, `cat_full` 0,17, `lgb_q` 0,08, `knn_reg` 0,02.

Test MAPE pagal segmentą: butai 17,8 %, namai 21,8 %, sklypai 49,9 %, komercinės / kita 51,3 %.

## Kuo skiriasi nuo dabartinės (v3)

Sklypams vienintelis plotas buvo traktuojamas kaip pastato plotas; nebuvo verslo perleidimo / žemės žymių,
vietovės kvartilių; **nebuvo neuroninių tinklų**.

Failai: `results.csv` (25 CV eksperimentai), `ensemble.json`.

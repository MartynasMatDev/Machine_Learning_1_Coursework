# Analizė

| Failas | Kas tai |
|---|---|
| [`EDA.md`](EDA.md) | **Duomenų analizė**: kainų pasiskirstymas, tipai, vietovės, trūkstamos reikšmės, duomenų klaidos, požymių ryšys su kaina, nuotraukos, geografija (10 grafikų) |
| [`RESULTS.md`](RESULTS.md) | **Rezultatų analizė**: ablacija, modelių palyginimas, ansamblio svoriai, paklaida pagal segmentą ir kainos lygį, prognozė vs tikra kaina, požymių svarba, versijų istorija (8 grafikai) |
| `eda.py` | sugeneruoja `EDA.md` ir `figures/eda_*.png` |
| `results_analysis.py` | sugeneruoja `RESULTS.md` ir `figures/res_*.png` |
| `style.py` | bendras grafikų stilius |
| `figures/` | visi grafikai (PNG) |
| `figures/modelio_schema.svg` / `.png` | pagrindinio modelio (ansamblio) schema |

```bash
python analysis/eda.py                 # reikia data/processed/base.parquet (models/prepare.py)
python analysis/results_analysis.py    # reikia reports/ ir data/processed/preds/ (run_all.py)
```

Abu skriptai paleidžiami ir automatiškai `run_all.py` pabaigoje.

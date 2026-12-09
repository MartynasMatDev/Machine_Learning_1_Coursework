# Analizė

| Failas | Kas tai |
|---|---|
| [`EDA.md`](EDA.md) | **Duomenų analizė**: kainų pasiskirstymas, tipai, vietovės, trūkstamos reikšmės, duomenų klaidos, požymių ryšys su kaina, nuotraukos, geografija (10 grafikų) |
| [`RESULTS.md`](RESULTS.md) | **Pagrindinio modelio (neuroninio tinklo) rezultatai**: palyginimas su ankstesnėmis versijomis, su / be nuotraukų, paklaida pagal segmentą ir kainos lygį, prognozė vs tikra kaina, požymių grupių ir atskirų požymių svarba, kurie nuotraukų objektai ir spalvos lemia kainą (7 grafikai) |
| `eda.py` | sugeneruoja `EDA.md` ir `figures/eda_*.png` |
| `results_analysis.py` | sugeneruoja `RESULTS.md` ir `figures/res_*.png` |
| `style.py` | bendras grafikų stilius |
| `figures/modelio_schema.svg` / `.png` | pagrindinio modelio schema |

```bash
python analysis/eda.py                 # reikia data/processed/base.parquet (models/prepare.py)
python analysis/results_analysis.py    # reikia models/main/ ir reports/results.csv (models/nn.py)
```

Ankstesnio ansamblio (v3) rezultatų analizė — [`experiments/v3_ansamblis/RESULTS.md`](../experiments/v3_ansamblis/RESULTS.md).

# Modeliai

```
models/
├── clip/                          # iš anksto apmokytas CLIP ViT-B/32 (ONNX)
│   ├── clip_vision.onnx           # nuotraukų enkoderis (336 MB, ne git'e)
│   ├── clip_text.onnx             # teksto enkoderis (243 MB, ne git'e)
│   └── bpe_simple_vocab_16e6.txt.gz   # OpenAI CLIP tokenizerio žodynas (git'e)
└── trained/                       # galutiniai modeliai, apmokyti ant viso train (ne git'e)
    ├── lgb_seeds.joblib           # LightGBM, 3 seed'ai  ─┐
    ├── cat_sel.joblib, cat_full.joblib   # CatBoost       │ main ansamblio nariai
    ├── xgb_full.joblib            # XGBoost               ─┘
    └── lgb_full, lgb_sel, lgb_q, lgb_sel_q, cat_q, rf_tab .joblib   # palyginimui
```

**Main modelis** — ansamblis, aprašytas `reports/ensemble.json`: svoriai, bendras ir segmentų daugikliai.
Jo nariai: `lgb_seeds`, `cat_sel`, `cat_full`, `xgb_full`, `knn_reg` (KNN — be failo, skaičiuojamas iš duomenų)
ir neuroniniai tinklai `nn_mlp`, `nn_huber`, `nn_img`, `nn_multi` (`src/nn.py`; tinklų svoriai šiuo metu
neišsaugomi — `src/nn.py --final` juos apmoko ir iš karto prognozuoja test rinkinį).

Kiekviename `.joblib` faile: `models` (apmokyti modeliai), `columns` (požymių tvarka), `cat_cols`, `opts`
(požymių grupės). Visi failai perkuriami `python run_all.py` (ONNX modeliai parsisiunčiami automatiškai).

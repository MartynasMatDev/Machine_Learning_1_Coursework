"""
Modelių katalogas: du neuroniniai tinklai (su nuotraukomis ir be jų) ir kitos grupės Random Forest atskaitai.
Metrikos skaitomos iš reports/results.csv; segmentų paklaidos skaičiuojamos gyvai (service.py).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

SEGMENTS = {"butai": ["apartment", "penthouse", "duplex", "studio"],
            "namai": ["villa", "townhouse", "finca"],
            "sklypai": ["plot"],
            "kita": ["commercial", "parking", "other"]}
SEGMENT_OF = {t: s for s, ts in SEGMENTS.items() for t in ts}

# Permutacinė požymių grupių svarba (analysis/RESULTS.md, 5 skyrius) — MAPE padidėjimas, p. p.
GROUP_IMPORTANCE = [
    {"group": "size", "delta": 43.37}, {"group": "location", "delta": 15.19},
    {"group": "tags", "delta": 14.08}, {"group": "image_attention", "delta": 5.27},
    {"group": "description", "delta": 3.90}, {"group": "image_objects", "delta": 1.52},
    {"group": "colors", "delta": 0.19},
]
IMAGE_FEATURE_IMPORTANCE = [
    {"feature": "clip_golf_mean", "delta": 0.269}, {"feature": "room_frac_bathroom", "delta": 0.157},
    {"feature": "room_quality_top3", "delta": 0.148}, {"feature": "clip_luxury_living_mean", "delta": 0.126},
    {"feature": "room_frac_kitchen", "delta": 0.101}, {"feature": "clip_modern_kitchen_max", "delta": 0.091},
    {"feature": "clip_marble_bath_mean", "delta": 0.087}, {"feature": "clip_sea_view_max", "delta": 0.083},
]


def _clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _metrics(d: dict | None) -> dict | None:
    if not d:
        return None
    keep = ("MAPE", "MdAPE", "MAE", "RMSE_log", "R2_log", "R2")
    return {k: round(float(d[k]), 4) for k in keep if k in d and d[k] is not None}


def build_catalog(root: Path, live: dict | None = None) -> list[dict]:
    """Grąžina modelių sąrašą (be tekstų — juos pateikia frontend'as). `live` — gyva statistika pagal modelį."""
    rep = pd.read_csv(root / "reports" / "results.csv")
    live = live or {}

    def nn(exp, ev):
        r = rep[(rep["exp"] == exp) & (rep["eval"] == ev)]
        return _metrics(r.iloc[0].to_dict()) if len(r) else None

    def segments(exp):
        st = live.get(exp)
        return st["segments"] if st else None

    models: list[dict] = [
        {"id": "nn_main", "family": "nn", "date": "2026-12-09", "live": True, "primary": True,
         "test": nn("nn_main", "test"), "cv": nn("nn_main", "CV"), "segments": segments("nn_main"),
         "group_importance": GROUP_IMPORTANCE, "image_feature_importance": IMAGE_FEATURE_IMPORTANCE},
        {"id": "nn_be_nuotrauku", "family": "nn", "date": "2026-12-09", "live": False, "primary": False,
         "test": nn("nn_be_nuotrauku", "test"), "cv": nn("nn_be_nuotrauku", "CV"),
         "segments": segments("nn_be_nuotrauku")},
        {"id": "baseline_rf", "family": "baseline", "date": None, "live": False, "primary": False,
         "test": {"MAPE": 30.0}, "cv": None, "segments": None, "approximate": True},
    ]
    ranked = sorted((m for m in models if m["test"] and "MAPE" in m["test"]), key=lambda m: m["test"]["MAPE"])
    for i, m in enumerate(ranked, 1):
        m["rank"] = i
    return models

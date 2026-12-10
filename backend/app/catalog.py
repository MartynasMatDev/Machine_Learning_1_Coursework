"""
Visų modelių katalogas: metrikos skaitomos iš projekto rezultatų failų
(reports/results.csv, experiments/*/ensemble.json, experiments/*/results.csv).

Gyvai paleidžiamas tik pagrindinis modelis (nn_main, svoriai models/main/). Ankstesnių versijų svoriai
į repozitoriją nedėti (experiments/*/models/ — .gitignore), todėl jų puslapiuose rodomi išsaugoti rezultatai.
"""
from __future__ import annotations

import json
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

# NN be nuotraukų: test MAPE pagal segmentą iš analysis/RESULTS.md (prognozės failai į git nededami)
NN_NO_IMG_SEGMENTS = {"butai": {"n": 855, "MAPE": 19.2}, "namai": {"n": 702, "MAPE": 24.4},
                      "sklypai": {"n": 120, "MAPE": 45.1}, "kita": {"n": 122, "MAPE": 55.8}}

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


def _ensemble(path: Path) -> dict:
    e = json.loads(path.read_text(encoding="utf-8"))
    test = e["test"]
    oof = e.get("oof", {})
    if "MAPE" not in test:                                   # v2 / v3: kelios poslinkio strategijos
        ch = e.get("chosen", "segmentu_poslinkiai")
        test, oof = test[ch], oof.get(ch, {})
    w = e["weights"]
    if isinstance(w, list):
        w = dict(zip(e["exps"], w))
    comps = sorted(({"name": k, "weight": round(float(v), 4)} for k, v in w.items() if v > 1e-3),
                   key=lambda c: -c["weight"])
    seg = e.get("test_by_segment")
    shifts = e.get("segment_shifts")
    return {"test": _metrics(test), "oof": _metrics(oof), "components": comps, "segments": seg,
            "segment_multipliers": {k: round(math.exp(v), 3) for k, v in shifts.items()} if shifts else None,
            "global_multiplier": round(math.exp(e["log_shift"]), 3) if "log_shift" in e else None}


def _experiments(path: Path) -> list[dict]:
    df = pd.read_csv(path)
    df["MAPE"] = pd.to_numeric(df["MAPE"], errors="coerce")
    df = df.dropna(subset=["MAPE"])
    out = []
    for r in df.itertuples():
        out.append({"exp": r.exp, "model": r.model, "opts": _clean(getattr(r, "opts", None)),
                    "MAPE": round(float(r.MAPE), 3),
                    "MdAPE": _clean(round(float(r.MdAPE), 3)) if hasattr(r, "MdAPE") else None,
                    "R2_log": _clean(round(float(r.R2_log), 4)) if hasattr(r, "R2_log") else None})
    return out


def build_catalog(root: Path, live: dict | None = None) -> list[dict]:
    """Grąžina modelių sąrašą (be tekstų — juos pateikia frontend'as)."""
    rep = pd.read_csv(root / "reports" / "results.csv")

    def nn(exp, ev):
        r = rep[(rep["exp"] == exp) & (rep["eval"] == ev)]
        return _metrics(r.iloc[0].to_dict()) if len(r) else None

    exp_dir = root / "experiments"
    models: list[dict] = []

    def safe(fn, *a):
        try:
            return fn(*a)
        except Exception:                                   # pragma: no cover — trūkstamas failas
            log.exception("nepavyko nuskaityti %s", a)
            return None

    main_entry = {
        "id": "nn_main", "family": "nn", "version": "main", "date": "2026-12-09", "live": True, "primary": True,
        "test": nn("nn_main", "test"), "cv": nn("nn_main", "CV"),
        "segments": (live or {}).get("segments"),
        "components": None,
        "group_importance": GROUP_IMPORTANCE, "image_feature_importance": IMAGE_FEATURE_IMPORTANCE,
    }
    models.append(main_entry)
    models.append({
        "id": "nn_be_nuotrauku", "family": "nn", "version": "main", "date": "2026-12-09", "live": False,
        "primary": False, "test": nn("nn_be_nuotrauku", "test"), "cv": nn("nn_be_nuotrauku", "CV"),
        "segments": NN_NO_IMG_SEGMENTS, "components": None,
    })
    for mid, folder, date in (("v3_ensemble", "v3_ansamblis", "2026-12-09"),
                              ("v2_ensemble", "v2_tekstas_geo_optuna", "2026-12-08"),
                              ("v1_ensemble", "v1_bazinis", "2026-12-08")):
        e = safe(_ensemble, exp_dir / folder / "ensemble.json") or {}
        ex = safe(_experiments, exp_dir / folder / "results.csv") or []
        models.append({"id": mid, "family": "ensemble", "version": mid.split("_")[0], "date": date, "live": False,
                       "primary": False, "test": e.get("test"), "cv": e.get("oof"),
                       "segments": e.get("segments"), "components": e.get("components"),
                       "segment_multipliers": e.get("segment_multipliers"),
                       "global_multiplier": e.get("global_multiplier"), "experiments": ex})
    models.append({"id": "baseline_rf", "family": "baseline", "version": "ref", "date": None, "live": False,
                   "primary": False, "test": {"MAPE": 30.0}, "cv": None, "segments": None, "components": None,
                   "approximate": True})
    # reitingas pagal test MAPE
    ranked = sorted((m for m in models if m["test"] and "MAPE" in m["test"]), key=lambda m: m["test"]["MAPE"])
    for i, m in enumerate(ranked, 1):
        m["rank"] = i
    return models

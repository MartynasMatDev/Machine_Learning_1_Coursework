"""
FastAPI servisas: pagrindinio modelio prognozės, modelių palyginimas, test rinkinio statistika
ir sukompiliuoto frontend'o (frontend/dist) pateikimas.

    uvicorn backend.app.main:app --host 0.0.0.0 --port 8000      # iš projekto šaknies
"""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .catalog import SEGMENTS
from .schemas import PropertyIn
from .service import ModelService
from .settings import settings

logging.basicConfig(level=settings.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("nt")

service = ModelService(settings.root)
IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/pjpeg", "image/png", "image/webp"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(service.load)
    yield


app = FastAPI(title="NT kainos — Costa del Sol", version="1.0.0", lifespan=lifespan,
              docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
app.add_middleware(GZipMiddleware, minimum_size=1024)
if settings.cors_origins:
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                       allow_headers=["*"])


@app.middleware("http")
async def headers(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "same-origin"
    resp.headers["X-Frame-Options"] = "DENY"
    if request.url.path.startswith("/api/"):
        resp.headers["Server-Timing"] = f"app;dur={1000 * (time.perf_counter() - t0):.1f}"
        resp.headers.setdefault("Cache-Control", "no-store")
    elif request.url.path.startswith("/assets/") and resp.status_code == 200:
        resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"   # failų vardai su hash
    return resp


def _ready():
    if not service.ready:
        raise HTTPException(503, "Modelis dar įkeliamas")


# ---------------------------------------------------------------- API
@app.get("/api/health")
def health():
    return {"status": "ok" if service.ready else "loading", "model": "nn_main",
            "load_seconds": service.load_seconds}


@app.get("/api/models")
def models():
    _ready()
    ranked = [m for m in service.catalog if m.get("rank")]
    return {"models": service.catalog, "primary": "nn_main",
            "most_accurate": min(ranked, key=lambda m: m["rank"])["id"],
            "live": {"n_params": service.n_params, "seeds": len(service.predictor.nets),
                     "manifest": service.predictor.manifest}}


@app.get("/api/models/{model_id}")
def model(model_id: str):
    _ready()
    for m in service.catalog:
        if m["id"] == model_id:
            return m
    raise HTTPException(404, "Modelis nerastas")


@app.get("/api/stats")
def stats():
    _ready()
    return service.live


@app.get("/api/options")
def options():
    _ready()
    return {"locations": service.locations, "title_kinds": service.title_kinds,
            "feature_tags": service.feature_tags, "price_range": service.price_range,
            "images_enabled": service.clip_available, "max_images": settings.max_images,
            "available_models": sorted(service.predictors),
            "segments": list(SEGMENTS)}


@app.get("/api/challenge/round")
def challenge_round(segment: str | None = Query(None, pattern="^(butai|namai|sklypai|kita)$"),
                    seed: int | None = Query(None, ge=0)):
    """Atsitiktinis atidėto test rinkinio objektas BE kainos (spėjimo žaidimui)."""
    _ready()
    rng = np.random.default_rng(seed)
    return service.property_public(service.random_index(rng, segment), reveal=False)


@app.get("/api/test-properties/{ref}")
def test_property(ref: str, reveal: bool = True):
    _ready()
    i = service.test_pos.get(ref)
    if i is None:
        raise HTTPException(404, "Objektas nerastas test rinkinyje")
    return service.property_public(i, reveal=reveal)


MODEL_Q = Query("nn_main", max_length=40, pattern="^[a-z0-9_]+$",
                description="modelio id; jei jo svorių nėra, naudojamas pagrindinis (nn_main)")


def _result(item: dict, images=None, model: str = "nn_main") -> dict:
    used = service.resolve(model)
    pred = service.predict([item], [images] if images is not None else None, used)[0]
    exp = service.explain(item, images, used)
    return {"model": used, "requested_model": model, "fallback": used != model,
            "prediction": {k: pred[k] for k in ("price", "price_low", "price_high", "type")},
            "image_highlights": service.highlights(pred["image_features"]) if images else None,
            "color_palette": service.color_summary(images), "explain": exp,
            "used_images": int(len(images["emb"])) if images else 0}


@app.post("/api/predict")
def predict(body: PropertyIn, model: str = MODEL_Q):
    _ready()
    return _result(body.to_item(), model=model)


@app.post("/api/predict/batch")
def predict_batch(body: list[PropertyIn]):
    _ready()
    if not 0 < len(body) <= settings.max_batch:
        raise HTTPException(422, f"1–{settings.max_batch} objektų")
    out = service.predict([b.to_item() for b in body])
    return [{k: o[k] for k in ("price", "price_low", "price_high", "type")} for o in out]


@app.post("/api/predict/images")
def predict_images(data: str = Form(...), images: list[UploadFile] = File(default_factory=list), model: str = MODEL_Q):
    """Kaip /api/predict, bet su nuotraukomis (multipart: `data` — JSON, `images` — failai)."""
    _ready()
    try:
        item = PropertyIn.model_validate(json.loads(data)).to_item()
    except (json.JSONDecodeError, ValidationError) as e:
        raise HTTPException(422, f"Neteisingi duomenys: {e}") from None
    if images and not service.clip_available:
        raise HTTPException(409, "Nuotraukų modelis (models/clip/clip_vision.onnx) neįdiegtas: "
                                 "python models/download_data.py --clip")
    if len(images) > settings.max_images:
        raise HTTPException(422, f"Daugiausia {settings.max_images} nuotraukų")
    if not images:
        return _result(item, model=model)
    limit = int(settings.max_image_mb * 2**20)
    with tempfile.TemporaryDirectory(prefix="nt_img_") as tmp:
        paths, names = [], []
        for i, f in enumerate(images):
            ext = Path(f.filename or "").suffix.lower()
            if (f.content_type or "").lower() not in IMAGE_TYPES and ext not in IMAGE_EXT:
                raise HTTPException(415, f"Nepalaikomas failo tipas: {f.filename} ({f.content_type})")
            dest = Path(tmp) / f"{i:02d}{ext if ext in IMAGE_EXT else '.jpg'}"
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out, length=1 << 20)
            if dest.stat().st_size > limit:
                raise HTTPException(413, f"Nuotrauka per didelė (> {settings.max_image_mb:g} MB)")
            paths.append(str(dest))
            names.append(f.filename or f"{i + 1}")
        enc = service.encode_images(paths, names)
    if not len(enc["emb"]):
        raise HTTPException(422, "Nepavyko nuskaityti nė vienos nuotraukos")
    return _result(item, enc, model)


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    log.exception("klaida: %s", exc)
    return JSONResponse({"detail": "Vidinė serverio klaida"}, status_code=500)


# ---------------------------------------------------------------- frontend (SPA)
dist = settings.static_dir
if (dist / "index.html").exists():
    if (dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        f = (dist / path).resolve()
        if path and f.is_file() and dist.resolve() in f.parents:
            return FileResponse(f)
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})
else:
    @app.get("/", include_in_schema=False)
    def no_frontend():
        return JSONResponse({"detail": "Frontend nesukompiliuotas: cd frontend && npm ci && npm run build "
                                       "(arba ./serve.sh)", "api_docs": "/api/docs"})

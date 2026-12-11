"""Serviso nustatymai (aplinkos kintamieji su prefiksu NT_)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _list(v: str) -> list[str]:
    return [x.strip() for x in v.split(",") if x.strip()]


@dataclass(frozen=True)
class Settings:
    root: Path = ROOT
    # sukompiliuotas frontend (npm run build → frontend/dist)
    static_dir: Path = Path(os.environ.get("NT_STATIC_DIR", ROOT / "frontend" / "dist"))
    # CORS — reikalingas tik kai frontend paleistas atskirai (pvz. Vite dev serveris)
    cors_origins: list[str] = field(default_factory=lambda: _list(os.environ.get("NT_CORS_ORIGINS", "")))
    max_images: int = int(os.environ.get("NT_MAX_IMAGES", "16"))
    max_image_mb: float = float(os.environ.get("NT_MAX_IMAGE_MB", "10"))
    max_batch: int = int(os.environ.get("NT_MAX_BATCH", "64"))
    log_level: str = os.environ.get("NT_LOG_LEVEL", "info")


settings = Settings()

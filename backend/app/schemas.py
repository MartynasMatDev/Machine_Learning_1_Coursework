from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class PropertyIn(BaseModel):
    """Objektas prognozei (laukai kaip models/predict.py)."""
    location: str = Field(..., min_length=2, max_length=200, examples=["Estepona, Costa del Sol"])
    title: str = Field(..., min_length=2, max_length=200, examples=["4 Bedroom Detached Villa"])
    bedrooms: float | None = Field(None, ge=0, le=100)
    bathrooms: float | None = Field(None, ge=0, le=100)
    indoor: float | None = Field(None, gt=0, le=1_000_000, description="pastato plotas, m²")
    outdoor: float | None = Field(None, ge=0, le=100_000_000, description="sklypo / terasos plotas, m²")
    features: list[str] = Field(default_factory=list, max_length=200)
    description: str = Field("", max_length=20_000)

    @field_validator("features")
    @classmethod
    def _strip(cls, v: list[str]) -> list[str]:
        out = []
        for t in v:
            t = str(t).strip()
            if t and t not in out and len(t) <= 100:
                out.append(t)
        return out

    def to_item(self) -> dict:
        return self.model_dump()

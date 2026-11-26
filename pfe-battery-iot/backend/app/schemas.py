"""Schémas Pydantic : validation stricte des mesures reçues (exigence F-02)."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class ReadingIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    device_id: str = Field(pattern=r"^[A-Za-z0-9_\-]{1,40}$", description="Identifiant de la source")
    seq: int = Field(ge=0, description="Compteur croissant côté firmware")
    ts_ms: Optional[int] = Field(default=None, ge=0, description="millis() de l'ESP32 à la mesure")
    age_ms: int = Field(default=0, ge=0, le=86_400_000,
                        description="Ancienneté de la mesure à l'envoi (données bufferisées hors ligne)")
    voltage: float = Field(ge=0.0, le=60.0, description="V")
    current: Optional[float] = Field(default=None, ge=-100.0, le=100.0, description="A")
    temperature: Optional[float] = Field(default=None, ge=-40.0, le=125.0, description="°C")


class Analysis(BaseModel):
    ml_status: str                       # ok | no_model | missing_sensor
    score: Optional[float] = None        # decision_function : plus bas = plus atypique
    ml_anomaly: bool = False
    rule_flags: list[str] = []
    anomaly: bool = False
    severity: str = "ok"                 # ok | warning | critical
    reasons: list[str] = []


class ReadingOut(BaseModel):
    id: Optional[int]
    duplicate: bool = False
    device_id: str
    ts: float                            # epoch s (serveur, corrigé de age_ms)
    analysis: Analysis

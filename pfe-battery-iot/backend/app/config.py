"""Configuration lue depuis les variables d'environnement (jamais de secret dans le code)."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("battery.config")

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_API_KEY = "change-me"


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Variable d'environnement {name} invalide : {raw!r}") from exc


@dataclass(frozen=True)
class Limits:
    """Seuils de sécurité "règles dures" (indépendants du ML). Défauts : 1 cellule Li-ion."""

    v_min: float = 2.8
    v_max: float = 4.25
    temp_max_c: float = 55.0
    current_abs_max_a: float = 5.0


@dataclass(frozen=True)
class Settings:
    api_key: str = DEFAULT_API_KEY
    db_path: str = str(BASE_DIR / "data" / "battery.sqlite3")
    model_path: str = str(BASE_DIR / "models" / "isolation_forest.joblib")
    offline_after_s: float = 15.0      # appareil considéré déconnecté après ce délai
    alert_cooldown_s: float = 10.0     # anti-spam : 1 alerte max / (appareil, type) / délai
    limits: Limits = field(default_factory=Limits)
    firebase_credentials: str = ""     # chemin du JSON de compte de service
    firebase_db_url: str = ""          # https://<projet>-default-rtdb.<region>.firebasedatabase.app

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls(
            api_key=os.getenv("API_KEY", DEFAULT_API_KEY),
            db_path=os.getenv("DB_PATH", str(BASE_DIR / "data" / "battery.sqlite3")),
            model_path=os.getenv("MODEL_PATH", str(BASE_DIR / "models" / "isolation_forest.joblib")),
            offline_after_s=_float("OFFLINE_AFTER_S", 15.0),
            alert_cooldown_s=_float("ALERT_COOLDOWN_S", 10.0),
            limits=Limits(
                v_min=_float("LIMIT_V_MIN", 2.8),
                v_max=_float("LIMIT_V_MAX", 4.25),
                temp_max_c=_float("LIMIT_TEMP_MAX_C", 55.0),
                current_abs_max_a=_float("LIMIT_CURRENT_ABS_MAX_A", 5.0),
            ),
            firebase_credentials=os.getenv("FIREBASE_CREDENTIALS", ""),
            firebase_db_url=os.getenv("FIREBASE_DB_URL", ""),
        )
        if s.api_key == DEFAULT_API_KEY:
            log.warning("API_KEY par défaut utilisée : définissez API_KEY dans l'environnement.")
        return s

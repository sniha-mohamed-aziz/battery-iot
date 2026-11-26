"""Détection d'anomalies : règles dures + Isolation Forest (scikit-learn, non réécrit)."""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Mapping, Optional

import joblib
import numpy as np

from .config import Limits
from .features import FEATURE_NAMES, to_matrix
from .schemas import Analysis

log = logging.getLogger("battery.detector")


class Detector:
    def __init__(self, model_path: str, limits: Limits):
        self.model_path = Path(model_path)
        self.limits = limits
        self._bundle: Optional[dict[str, Any]] = None
        self._lock = threading.Lock()
        self.load()

    # ------------------------------------------------------------------ modèle
    def load(self) -> bool:
        """(Re)charge le modèle depuis le disque. Retourne True si un modèle est actif."""
        if not self.model_path.exists():
            log.warning("Aucun modèle à %s : seules les règles dures sont actives.", self.model_path)
            with self._lock:
                self._bundle = None
            return False
        bundle = joblib.load(self.model_path)
        for key in ("model", "scaler", "feature_names", "threshold"):
            if key not in bundle:
                raise ValueError(f"Modèle invalide : clé manquante {key!r}")
        if list(bundle["feature_names"]) != FEATURE_NAMES:
            raise ValueError(
                f"Features du modèle {bundle['feature_names']} != features serveur {FEATURE_NAMES}. "
                "Ré-entraînez le modèle avec ml/train_eval.py."
            )
        with self._lock:
            self._bundle = bundle
        log.info("Modèle chargé : %s", self.model_path)
        return True

    def info(self) -> dict[str, Any]:
        with self._lock:
            b = self._bundle
        if b is None:
            return {"loaded": False, "path": str(self.model_path)}
        return {
            "loaded": True,
            "path": str(self.model_path),
            "threshold": float(b["threshold"]),
            "feature_names": list(b["feature_names"]),
            "meta": b.get("meta", {}),
        }

    # ----------------------------------------------------------------- analyse
    def _rules(self, v: float, i: Optional[float], t: Optional[float]) -> list[str]:
        L = self.limits
        flags: list[str] = []
        if v < L.v_min:
            flags.append(f"tension_basse:{v:.3f}V<{L.v_min}V")
        if v > L.v_max:
            flags.append(f"tension_haute:{v:.3f}V>{L.v_max}V")
        if t is not None and t > L.temp_max_c:
            flags.append(f"temperature_haute:{t:.1f}C>{L.temp_max_c}C")
        if i is not None and abs(i) > L.current_abs_max_a:
            flags.append(f"courant_eleve:{abs(i):.2f}A>{L.current_abs_max_a}A")
        return flags

    def analyze(
        self,
        voltage: float,
        current: Optional[float],
        temperature: Optional[float],
        features: Optional[Mapping[str, float]],
    ) -> Analysis:
        rule_flags = self._rules(voltage, current, temperature)

        with self._lock:
            bundle = self._bundle

        score: Optional[float] = None
        ml_anomaly = False
        if bundle is None:
            ml_status = "no_model"
        elif features is None:
            ml_status = "missing_sensor"
        else:
            ml_status = "ok"
            names = list(bundle["feature_names"])
            x = bundle["scaler"].transform(to_matrix(features, names))
            score = float(bundle["model"].decision_function(x)[0])
            ml_anomaly = bool(score < float(bundle["threshold"]))

        reasons = list(rule_flags)
        if ml_anomaly:
            reasons.append(f"ml_score:{score:.4f}<seuil:{float(bundle['threshold']):.4f}")  # type: ignore[index]

        if rule_flags:
            severity = "critical"
        elif ml_anomaly:
            severity = "warning"
        else:
            severity = "ok"

        return Analysis(
            ml_status=ml_status,
            score=None if score is None or not np.isfinite(score) else score,
            ml_anomaly=ml_anomaly,
            rule_flags=rule_flags,
            anomaly=bool(rule_flags) or ml_anomaly,
            severity=severity,
            reasons=reasons,
        )

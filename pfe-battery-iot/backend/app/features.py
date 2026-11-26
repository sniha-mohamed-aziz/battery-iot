"""Calcul des variables (features) partagé entre l'entraînement hors ligne et le temps réel.

Un seul contrat pour les deux chemins évite le "training/serving skew" : le modèle voit en
production exactement les mêmes variables que pendant l'entraînement (vérifié par test unitaire).

Variables (par échantillon) :
    voltage      tension mesurée (V)
    current      courant mesuré (A)         -- convention de signe : voir README
    temperature  température (°C)
    power        voltage * current (W)
    dv_dt        pente de la tension sur HORIZON_S (V/s)
    di_dt        pente du courant sur HORIZON_S (A/s)
    dtemp_dt     pente de la température sur HORIZON_S (°C/s)

POURQUOI UN HORIZON FIXE ?
Une dérivée "échantillon précédent -> courant" dépend de la fréquence d'échantillonnage : le bruit de
mesure divisé par un petit dt explose. Un modèle entraîné sur une dataset échantillonnée toutes les 10 s
verrait alors toute mesure d'un ESP32 échantillonnant toutes les 2 s comme anormale (constaté en test).
Ici la pente est calculée entre la mesure courante et la mesure la plus récente âgée d'AU MOINS
HORIZON_S secondes : même échelle temporelle quelle que soit la fréquence (tant qu'elle est < HORIZON_S).
Tant qu'aucune mesure assez ancienne n'existe (début de cycle/démarrage), les pentes valent 0.
Cela ne supprime pas les autres écarts de distribution dataset/prototype : voir ml/compare_distributions.py.
"""
from __future__ import annotations

import math
from typing import Deque, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

FEATURE_NAMES: list[str] = [
    "voltage",
    "current",
    "temperature",
    "power",
    "dv_dt",
    "di_dt",
    "dtemp_dt",
]

HORIZON_S = 30.0     # fenêtre de calcul des pentes
MAX_GAP_S = 600.0    # si la référence est plus vieille que ça (trou dans les données) : pente = 0

Sample = Mapping[str, Optional[float]]


# ------------------------------------------------------------------ temps réel
def _reference(t_s: float, history: Sequence[Sample]) -> Optional[Sample]:
    """Mesure la plus récente âgée d'au moins HORIZON_S, ou None."""
    for s in reversed(history):
        if float(s["t_s"]) <= t_s - HORIZON_S:  # type: ignore[arg-type]
            return s
    return None


def live_features(cur: Sample, history: Sequence[Sample]) -> Optional[dict[str, float]]:
    """Features d'un échantillon temps réel.

    `cur` : t_s, voltage, current, temperature. `history` : mesures précédentes du même appareil,
    par t_s croissant (voir `push_history`). Retourne None si une mesure nécessaire est absente
    (capteur manquant) : le modèle ML n'est alors pas appliqué (les règles dures, elles, le sont).
    """
    v, i, t = cur.get("voltage"), cur.get("current"), cur.get("temperature")
    if v is None or i is None or t is None:
        return None
    if not all(math.isfinite(float(x)) for x in (v, i, t)):
        return None

    dv = di = dtemp = 0.0
    ref = _reference(float(cur["t_s"]), history)  # type: ignore[arg-type]
    if ref is not None:
        dt = float(cur["t_s"]) - float(ref["t_s"])  # type: ignore[arg-type]
        rv, ri, rt = ref.get("voltage"), ref.get("current"), ref.get("temperature")
        if 0 < dt <= MAX_GAP_S and rv is not None and ri is not None and rt is not None:
            dv, di, dtemp = (v - rv) / dt, (i - ri) / dt, (t - rt) / dt
    return {
        "voltage": float(v), "current": float(i), "temperature": float(t),
        "power": float(v * i), "dv_dt": float(dv), "di_dt": float(di), "dtemp_dt": float(dtemp),
    }


def push_history(history: Deque[dict], cur: dict) -> bool:
    """Ajoute `cur` à l'historique (ordre chronologique strict) et élague les mesures inutiles.

    Retourne False (sans rien ajouter) si `cur` n'est pas plus récent que la dernière mesure
    (arrivée dans le désordre ou doublon temporel).
    """
    if history and float(cur["t_s"]) <= float(history[-1]["t_s"]):
        return False
    history.append(cur)
    # Garde une seule mesure plus ancienne que l'horizon (la référence) ; supprime les autres.
    limit = float(cur["t_s"]) - HORIZON_S
    while len(history) >= 2 and float(history[1]["t_s"]) <= limit:
        history.popleft()
    return True


# ------------------------------------------------------------------- hors ligne
def compute_features_frame(
    df: pd.DataFrame,
    time_col: str = "time_s",
    group_cols: Sequence[str] = ("battery_id", "cycle"),
) -> pd.DataFrame:
    """Équivalent hors ligne de `live_features`, calculé à l'intérieur de chaque groupe (batterie, cycle).

    Les pentes ne traversent jamais la frontière de deux cycles. Le DataFrame d'entrée doit contenir
    voltage, current, temperature, `time_col` et les colonnes de groupe.
    """
    required = {"voltage", "current", "temperature", time_col, *group_cols}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    out = df.sort_values([*group_cols, time_col]).reset_index(drop=True).copy()
    n = len(out)
    slopes = {c: np.zeros(n) for c in ("dv_dt", "di_dt", "dtemp_dt")}
    src = {"dv_dt": "voltage", "di_dt": "current", "dtemp_dt": "temperature"}

    for _, idx in out.groupby(list(group_cols), sort=False).indices.items():
        idx = np.asarray(idx)
        t = out[time_col].to_numpy()[idx].astype(float)
        # position de la dernière mesure dont t <= t_courant - HORIZON_S
        ref = np.searchsorted(t, t - HORIZON_S, side="right") - 1
        valid = ref >= 0
        ref_c = np.where(valid, ref, 0)
        dt = t - t[ref_c]
        valid &= (dt > 0) & (dt <= MAX_GAP_S)
        safe_dt = np.where(valid, dt, 1.0)
        for name, col in src.items():
            x = out[col].to_numpy()[idx].astype(float)
            slopes[name][idx] = np.where(valid, (x - x[ref_c]) / safe_dt, 0.0)

    for name, arr in slopes.items():
        out[name] = arr
    out["power"] = out["voltage"] * out["current"]
    return out


def to_matrix(features: Mapping[str, float], names: Sequence[str] = FEATURE_NAMES) -> np.ndarray:
    return np.array([[features[n] for n in names]], dtype=float)


__all__ = ["FEATURE_NAMES", "HORIZON_S", "live_features", "push_history", "compute_features_frame", "to_matrix"]

"""Génère un jeu de données SYNTHÉTIQUE de cycles de décharge Li-ion.

Sert UNIQUEMENT à tester la chaîne (préparation -> entraînement -> évaluation -> API)
sans dépendre d'un téléchargement. Ce n'est PAS un substitut à CALCE / NASA : ne jamais
présenter de résultats obtenus sur ces données comme des résultats scientifiques.

Convention de signe (identique à NASA PCoE) : courant négatif = décharge.

Usage :
    python generate_synthetic.py --out data/synthetic_raw.csv --batteries 6 --cycles 40
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def simulate_cycle(rng: np.random.Generator, cycle: int, fade_per_cycle: float, dt: float,
                   i_dis: float, t_amb: float) -> pd.DataFrame:
    duration = 3200.0 * (1.0 - fade_per_cycle * cycle)          # la capacité baisse avec le vieillissement
    t = np.arange(0.0, duration, dt)
    soc = 1.0 - t / duration
    r_int = 0.08 * (1.0 + 0.01 * cycle)                         # résistance interne croissante
    ocv = 3.0 + 1.15 * soc ** 0.6 + 0.12 * soc                  # courbe tension à vide simplifiée
    current = -i_dis + rng.normal(0, 0.01, t.size)
    voltage = ocv + current * r_int + rng.normal(0, 0.004, t.size)
    temp = t_amb + 9.0 * (t / duration) ** 1.3 + rng.normal(0, 0.15, t.size)
    return pd.DataFrame({"time_s": t, "voltage": voltage, "current": current, "temperature": temp})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batteries", type=int, default=6)
    ap.add_argument("--cycles", type=int, default=40)
    ap.add_argument("--dt", type=float, default=10.0, help="pas d'échantillonnage (s)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    frames = []
    for b in range(a.batteries):
        fade = rng.uniform(0.002, 0.005)
        i_dis = rng.choice([1.0, 1.5, 2.0])
        t_amb = rng.uniform(22.0, 28.0)
        for c in range(1, a.cycles + 1):
            df = simulate_cycle(rng, c, fade, a.dt, i_dis, t_amb)
            df.insert(0, "cycle", c)
            df.insert(0, "battery_id", f"SYN{b + 1:02d}")
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"{len(out)} lignes, {a.batteries} batteries, {a.cycles} cycles -> {a.out}")


if __name__ == "__main__":
    main()

"""Préparation reproductible d'une dataset publique vers un CSV standard.

Schéma de sortie : battery_id, cycle, time_s, voltage, current, temperature
(unités : s, V, A, °C ; courant négatif = décharge si la source suit cette convention).

Deux modes :

1) CSV générique (CALCE exporté en CSV, ou autre) -- vous indiquez la correspondance des colonnes :
    python prepare_dataset.py csv --input raw.csv --output data/clean.csv \\
        --battery-id CS2_35 --map time_s=Test_Time\\(s\\) voltage=Voltage\\(V\\) \\
        current=Current\\(A\\) temperature=Temperature --cycle-col Cycle_Index
   (--battery-col si le fichier contient plusieurs batteries ; --current-scale 0.001 pour mA -> A.)

2) NASA PCoE (.mat, p. ex. B0005.mat) :
    python prepare_dataset.py nasa-mat --input B0005.mat --output data/B0005.csv --mode discharge
   (répéter la commande par batterie puis concaténer, ou utiliser --append.)

Le script affiche un rapport de nettoyage (lignes supprimées par cause). Vérifiez toujours la
documentation de la source (unités, licence, conditions d'accès) AVANT de citer des résultats.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STD_COLS = ["battery_id", "cycle", "time_s", "voltage", "current", "temperature"]
# Plages physiques plausibles pour UNE cellule Li-ion : en dehors = erreur de capteur/unité.
PLAUSIBLE = {"voltage": (0.0, 5.0), "current": (-50.0, 50.0), "temperature": (-40.0, 120.0)}


def clean(df: pd.DataFrame, source: str) -> pd.DataFrame:
    n0 = len(df)
    report: dict[str, int] = {}
    for c in ("time_s", "voltage", "current", "temperature"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    before = len(df)
    df = df.dropna(subset=["time_s", "voltage", "current", "temperature"])
    report["valeurs_manquantes_ou_non_numeriques"] = before - len(df)

    before = len(df)
    mask = pd.Series(True, index=df.index)
    for c, (lo, hi) in PLAUSIBLE.items():
        mask &= df[c].between(lo, hi)
    df = df[mask]
    report["hors_plage_physique"] = before - len(df)

    before = len(df)
    df = df.sort_values(["battery_id", "cycle", "time_s"])
    df = df.drop_duplicates(subset=["battery_id", "cycle", "time_s"], keep="first")
    report["doublons_horodatage"] = before - len(df)

    # Normalise le temps : secondes depuis le début de chaque (batterie, cycle).
    df["time_s"] = df["time_s"] - df.groupby(["battery_id", "cycle"])["time_s"].transform("min")

    # Supprime les cycles trop courts pour calculer des dérivées.
    sizes = df.groupby(["battery_id", "cycle"])["time_s"].transform("size")
    before = len(df)
    df = df[sizes >= 10]
    report["cycles_trop_courts(<10 points)"] = before - len(df)

    print(f"[{source}] {n0} lignes lues -> {len(df)} conservées")
    for k, v in report.items():
        print(f"   - {k}: {v}")
    if df.empty:
        sys.exit("Erreur : plus aucune ligne après nettoyage. Vérifiez la correspondance des colonnes et les unités.")
    return df[STD_COLS].reset_index(drop=True)


def parse_map(pairs: list[str]) -> dict[str, str]:
    mapping = {}
    for p in pairs:
        if "=" not in p:
            sys.exit(f"--map attend std=colonne_source, reçu : {p!r}")
        std, src = p.split("=", 1)
        mapping[std] = src
    missing = {"time_s", "voltage", "current", "temperature"} - set(mapping)
    if missing:
        sys.exit(f"--map doit définir : {sorted(missing)}")
    return mapping


def from_csv(a: argparse.Namespace) -> pd.DataFrame:
    mapping = parse_map(a.map)
    raw = pd.read_csv(a.input)
    for std, src in mapping.items():
        if src not in raw.columns:
            sys.exit(f"Colonne {src!r} introuvable. Colonnes disponibles : {list(raw.columns)}")
    df = pd.DataFrame({std: raw[src] for std, src in mapping.items()})
    df["time_s"] = pd.to_numeric(df["time_s"], errors="coerce") * a.time_scale
    df["voltage"] = pd.to_numeric(df["voltage"], errors="coerce") * a.voltage_scale
    df["current"] = pd.to_numeric(df["current"], errors="coerce") * a.current_scale
    if a.battery_col:
        df["battery_id"] = raw[a.battery_col].astype(str)
    elif a.battery_id:
        df["battery_id"] = a.battery_id
    else:
        sys.exit("Indiquez --battery-id ou --battery-col.")
    df["cycle"] = raw[a.cycle_col] if a.cycle_col else 1
    return clean(df, a.input)


def from_nasa_mat(a: argparse.Namespace) -> pd.DataFrame:
    from scipy.io import loadmat

    mat = loadmat(a.input, simplify_cells=True)
    keys = [k for k in mat if not k.startswith("__")]
    if not keys:
        sys.exit("Fichier .mat vide.")
    name = a.battery_id or keys[0]
    cycles = mat[keys[0]]["cycle"]
    frames = []
    k = 0
    for c in cycles:
        if str(c["type"]).lower() != a.mode:
            continue
        k += 1
        d = c["data"]
        try:
            frames.append(pd.DataFrame({
                "battery_id": name, "cycle": k,
                "time_s": np.atleast_1d(d["Time"]).astype(float),
                "voltage": np.atleast_1d(d["Voltage_measured"]).astype(float),
                "current": np.atleast_1d(d["Current_measured"]).astype(float),
                "temperature": np.atleast_1d(d["Temperature_measured"]).astype(float),
            }))
        except KeyError as exc:
            sys.exit(f"Champ NASA manquant dans le cycle {k} : {exc}. Champs : {list(d.keys())}")
    if not frames:
        sys.exit(f"Aucun cycle de type {a.mode!r} dans {a.input}.")
    return clean(pd.concat(frames, ignore_index=True), a.input)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("csv")
    pc.add_argument("--input", required=True)
    pc.add_argument("--output", required=True)
    pc.add_argument("--map", nargs="+", required=True, metavar="std=source")
    pc.add_argument("--battery-id")
    pc.add_argument("--battery-col")
    pc.add_argument("--cycle-col")
    pc.add_argument("--time-scale", type=float, default=1.0, help="facteur vers secondes")
    pc.add_argument("--voltage-scale", type=float, default=1.0, help="facteur vers volts")
    pc.add_argument("--current-scale", type=float, default=1.0, help="facteur vers ampères")
    pc.add_argument("--append", action="store_true")

    pn = sub.add_parser("nasa-mat")
    pn.add_argument("--input", required=True)
    pn.add_argument("--output", required=True)
    pn.add_argument("--mode", choices=["charge", "discharge"], default="discharge")
    pn.add_argument("--battery-id")
    pn.add_argument("--append", action="store_true")

    a = ap.parse_args()
    df = from_csv(a) if a.cmd == "csv" else from_nasa_mat(a)

    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.append and out.exists():
        df = pd.concat([pd.read_csv(out), df], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"-> {out} ({len(df)} lignes, {df['battery_id'].nunique()} batterie(s), "
          f"{df.groupby(['battery_id', 'cycle']).ngroups} cycle(s))")


if __name__ == "__main__":
    main()

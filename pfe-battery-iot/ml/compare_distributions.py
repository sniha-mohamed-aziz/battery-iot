"""Compare les distributions de la dataset publique et des mesures réelles du prototype.

Exigence du cahier des charges (§7) : comparer variables et distributions AVANT d'utiliser le modèle
entraîné sur des données publiques avec les mesures en direct.

Entrées :
  --dataset  CSV préparé (prepare_dataset.py)
  --live     CSV exporté par l'API : GET /api/export.csv?device_id=esp32-01

Sortie : tableau (moyenne, écart-type, quantiles) + test de Kolmogorov-Smirnov par variable + avertissement
si les distributions diffèrent fortement (le modèle risque alors de signaler tout comme anormal).

    python compare_distributions.py --dataset data/clean.csv --live esp32-01_readings.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.features import FEATURE_NAMES, compute_features_frame  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--live", required=True)
    ap.add_argument("--ks-warn", type=float, default=0.5, help="statistique KS au-delà de laquelle on avertit")
    a = ap.parse_args()

    ds = compute_features_frame(pd.read_csv(a.dataset).assign(battery_id=lambda d: d["battery_id"].astype(str)))

    lv = pd.read_csv(a.live)
    lv = lv.dropna(subset=["voltage", "current", "temperature"])
    if len(lv) < 20:
        sys.exit("Trop peu de mesures live complètes (< 20) pour comparer.")
    lv = lv.assign(battery_id=lv["device_id"].astype(str), cycle=1, time_s=lv["ts"] - lv["ts"].min())
    lv = compute_features_frame(lv[["battery_id", "cycle", "time_s", "voltage", "current", "temperature"]])

    rows = []
    for f in FEATURE_NAMES:
        ks = ks_2samp(ds[f].dropna(), lv[f].dropna())
        rows.append({
            "feature": f,
            "ds_mean": ds[f].mean(), "ds_std": ds[f].std(), "ds_p05": ds[f].quantile(.05), "ds_p95": ds[f].quantile(.95),
            "live_mean": lv[f].mean(), "live_std": lv[f].std(), "live_p05": lv[f].quantile(.05), "live_p95": lv[f].quantile(.95),
            "ks_stat": ks.statistic, "ks_pvalue": ks.pvalue,
        })
    table = pd.DataFrame(rows).set_index("feature")
    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        print(table)

    bad = table.index[table["ks_stat"] > a.ks_warn].tolist()
    if bad:
        print(f"\nATTENTION : forte divergence (KS>{a.ks_warn}) sur {bad}. Le modèle entraîné sur la dataset "
              "n'est probablement PAS transférable tel quel : ré-entraînez sur des mesures du prototype "
              "(en fonctionnement normal) ou n'utilisez que les règles dures pour les données live.")
    else:
        print("\nPas de divergence majeure détectée par le test KS (cela ne prouve pas la transférabilité).")


if __name__ == "__main__":
    main()

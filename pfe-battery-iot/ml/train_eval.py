"""Entraînement et évaluation d'Isolation Forest sur un CSV préparé (voir prepare_dataset.py).

Protocole (à décrire dans le rapport) :
  * Découpage PAR BATTERIE (pas par ligne) : aucune batterie du test n'est vue à l'entraînement,
    ce qui évite la fuite de données entre échantillons voisins d'un même cycle.
    S'il n'y a qu'une seule batterie, découpage chronologique par cycles (premiers cycles = train).
  * Apprentissage NON supervisé sur les données d'entraînement (supposées majoritairement normales).
  * Seuil de décision = quantile `--fpr-target` des scores d'entraînement (fixé SANS regarder le test).
  * Évaluation :
      1. Taux de fausses alertes sur le test propre (aucune anomalie ajoutée) -- métrique la plus honnête
         quand il n'y a pas de labels réels ;
      2. Métriques de détection (précision, rappel, F1, ROC-AUC, PR-AUC) sur le test avec anomalies
         ARTIFICIELLES injectées (pic de température, chute de tension, surcourant). Ces résultats mesurent
         la capacité à retrouver des anomalies simulées, PAS la précision sur de vraies pannes ;
      3. Comparaison avec les seules règles dures (seuils fixes) pour voir ce que le ML apporte.
  * Si le CSV contient une colonne `label` (1 = anomalie réelle annotée), elle est utilisée à la place de
    l'injection.

Usage :
    python train_eval.py --data data/clean.csv --model-out ../backend/models/isolation_forest.joblib \\
        --report-dir reports
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import (average_precision_score, precision_recall_curve,  # noqa: E402
                             roc_auc_score, roc_curve)
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.config import Limits  # noqa: E402
from app.features import FEATURE_NAMES, compute_features_frame  # noqa: E402

ANOMALY_TYPES = ("temp_spike", "voltage_drop", "current_surge")


def split_by_battery(df: pd.DataFrame, test_frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    batteries = sorted(df["battery_id"].unique())
    if len(batteries) >= 2:
        rng = np.random.default_rng(seed)
        shuffled = list(rng.permutation(batteries))
        n_test = max(1, int(round(test_frac * len(batteries))))
        test_b = sorted(shuffled[:n_test])
        train_b = sorted(shuffled[n_test:])
        info = {"split": "par_batterie", "train_batteries": train_b, "test_batteries": test_b}
        return df[df["battery_id"].isin(train_b)], df[df["battery_id"].isin(test_b)], info
    # Une seule batterie : coupure chronologique par cycle.
    cycles = sorted(df["cycle"].unique())
    if len(cycles) < 5:
        sys.exit("Données insuffisantes : il faut >= 2 batteries ou >= 5 cycles.")
    cut = cycles[int(len(cycles) * (1 - test_frac))]
    info = {"split": "chronologique_par_cycle", "train_batteries": batteries, "test_batteries": batteries,
            "cycle_cut": int(cut)}
    return df[df["cycle"] < cut], df[df["cycle"] >= cut], info


def inject_anomalies(df: pd.DataFrame, rate: float, seg_len: int, seed: int) -> pd.DataFrame:
    """Ajoute des anomalies artificielles sur les mesures brutes (avant calcul des features)."""
    rng = np.random.default_rng(seed)
    df = df.sort_values(["battery_id", "cycle", "time_s"]).reset_index(drop=True).copy()
    gid = df.groupby(["battery_id", "cycle"], sort=False).ngroup().to_numpy()
    n = len(df)
    label = np.zeros(n, dtype=int)
    atype = np.array([""] * n, dtype=object)
    v = df["voltage"].to_numpy().copy()
    i = df["current"].to_numpy().copy()
    t = df["temperature"].to_numpy().copy()

    n_events = max(1, int(rate * n / seg_len))
    placed, attempts = 0, 0
    while placed < n_events and attempts < n_events * 50:
        attempts += 1
        s = int(rng.integers(0, n - seg_len))
        e = s + seg_len
        if gid[s] != gid[e - 1] or label[max(0, s - 2):e + 2].any():
            continue
        kind = ANOMALY_TYPES[placed % len(ANOMALY_TYPES)]
        if kind == "temp_spike":
            t[s:e] += rng.uniform(12.0, 25.0)
        elif kind == "voltage_drop":
            v[s:e] -= rng.uniform(0.3, 0.7)
        else:
            i[s:e] *= rng.uniform(2.5, 4.0)
        label[s:e] = 1
        atype[s:e] = kind
        placed += 1

    df["voltage"], df["current"], df["temperature"] = v, i, t
    df["label"], df["atype"] = label, atype
    return df


def threshold_metrics(y: np.ndarray, flagged: np.ndarray) -> dict:
    tp = int(((y == 1) & flagged).sum())
    fp = int(((y == 0) & flagged).sum())
    fn = int(((y == 1) & ~flagged).sum())
    tn = int(((y == 0) & ~flagged).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1,
            "false_positive_rate": fpr}


def rules_flag(df: pd.DataFrame, L: Limits) -> np.ndarray:
    return ((df["voltage"] < L.v_min) | (df["voltage"] > L.v_max) |
            (df["temperature"] > L.temp_max_c) | (df["current"].abs() > L.current_abs_max_a)).to_numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model-out", default=str(Path(__file__).resolve().parents[1] / "backend/models/isolation_forest.joblib"))
    ap.add_argument("--report-dir", default="reports")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--fpr-target", type=float, default=0.01,
                    help="part des données d'entraînement au-dessous du seuil (fausses alertes visées)")
    ap.add_argument("--inject-rate", type=float, default=0.02, help="part de lignes de test anomales")
    ap.add_argument("--segment-len", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    raw = pd.read_csv(a.data)
    need = {"battery_id", "cycle", "time_s", "voltage", "current", "temperature"}
    if need - set(raw.columns):
        sys.exit(f"Colonnes manquantes : {sorted(need - set(raw.columns))} (utilisez prepare_dataset.py)")
    raw["battery_id"] = raw["battery_id"].astype(str)

    train_raw, test_raw, split_info = split_by_battery(raw, a.test_frac, a.seed)
    print(f"Split : {split_info['split']} | train={len(train_raw)} lignes, test={len(test_raw)} lignes")
    print(f"  train batteries: {split_info['train_batteries']} | test batteries: {split_info['test_batteries']}")

    # ----------------------------------------------------------- entraînement
    train_f = compute_features_frame(train_raw)
    X_train = train_f[FEATURE_NAMES].to_numpy()
    scaler = StandardScaler().fit(X_train)
    model = IsolationForest(n_estimators=a.n_estimators, contamination="auto", random_state=a.seed, n_jobs=-1)
    model.fit(scaler.transform(X_train))
    train_scores = model.decision_function(scaler.transform(X_train))
    threshold = float(np.quantile(train_scores, a.fpr_target))

    # -------------------------------------------------------------- évaluation
    def score(df_feat: pd.DataFrame) -> np.ndarray:
        return model.decision_function(scaler.transform(df_feat[FEATURE_NAMES].to_numpy()))

    results: dict = {}

    clean_f = compute_features_frame(test_raw)
    clean_scores = score(clean_f)
    fa = float((clean_scores < threshold).mean())
    results["clean_test"] = {"n": int(len(clean_f)), "false_alarm_rate_ml": fa,
                             "target_fpr": a.fpr_target,
                             "false_alarm_rate_rules": float(rules_flag(clean_f, Limits()).mean())}
    print(f"\n[1] Test propre : fausses alertes ML = {fa:.3%} (cible {a.fpr_target:.1%}) | "
          f"règles = {results['clean_test']['false_alarm_rate_rules']:.3%}")

    if "label" in test_raw.columns:
        test_lab = test_raw.copy()
        test_lab["atype"] = np.where(test_lab["label"] == 1, "annotee", "")
        label_source = "labels_reels_du_dataset"
    else:
        test_lab = inject_anomalies(test_raw, a.inject_rate, a.segment_len, a.seed + 1)
        label_source = "anomalies_artificielles_injectees"
    test_f = compute_features_frame(test_lab)
    y = test_f["label"].to_numpy().astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        sys.exit("Le test ne contient qu'une seule classe : impossible de calculer les métriques.")
    s = score(test_f)
    anomaly_score = -s                                        # plus grand = plus atypique
    flagged_ml = s < threshold
    flagged_rules = rules_flag(test_f, Limits())

    results["labels"] = label_source
    results["test_with_anomalies"] = {
        "n": int(len(y)), "n_anomalous_rows": int(y.sum()),
        "roc_auc": float(roc_auc_score(y, anomaly_score)),
        "pr_auc": float(average_precision_score(y, anomaly_score)),
        "ml": threshold_metrics(y, flagged_ml),
        "rules_only": threshold_metrics(y, flagged_rules),
        "rules_or_ml": threshold_metrics(y, flagged_ml | flagged_rules),
        "recall_by_type_ml": {
            t: float(flagged_ml[(test_f["atype"] == t).to_numpy()].mean())
            for t in sorted(set(test_f["atype"]) - {""})
        },
        "recall_by_type_rules": {
            t: float(flagged_rules[(test_f["atype"] == t).to_numpy()].mean())
            for t in sorted(set(test_f["atype"]) - {""})
        },
    }
    r = results["test_with_anomalies"]
    print(f"\n[2] Test avec anomalies ({label_source}) : {r['n_anomalous_rows']}/{r['n']} lignes anomales")
    print(f"    ROC-AUC={r['roc_auc']:.3f}  PR-AUC={r['pr_auc']:.3f}")
    for name in ("ml", "rules_only", "rules_or_ml"):
        m = r[name]
        print(f"    {name:12s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} FPR={m['false_positive_rate']:.3%}")
    print(f"    rappel ML par type    : { {k: round(v, 3) for k, v in r['recall_by_type_ml'].items()} }")
    print(f"    rappel règles par type: { {k: round(v, 3) for k, v in r['recall_by_type_rules'].items()} }")

    # ---------------------------------------------------------------- sorties
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_file": str(a.data), "n_train_rows": int(len(X_train)),
        "fpr_target": a.fpr_target, "n_estimators": a.n_estimators, "seed": a.seed,
        "sklearn_version": sklearn.__version__, **split_info,
    }
    bundle = {"model": model, "scaler": scaler, "feature_names": FEATURE_NAMES,
              "threshold": threshold, "meta": meta}
    model_out = Path(a.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_out)
    print(f"\nModèle -> {model_out} (seuil={threshold:.4f})")

    rep = Path(a.report_dir)
    rep.mkdir(parents=True, exist_ok=True)
    (rep / "metrics.json").write_text(json.dumps({"meta": meta, "threshold": threshold, **results},
                                                 indent=2, ensure_ascii=False), encoding="utf-8")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    fpr_, tpr_, _ = roc_curve(y, anomaly_score)
    ax[0].plot(fpr_, tpr_, label=f"AUC={r['roc_auc']:.3f}")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title="ROC (anomalies injectées)" if label_source.startswith("anomalies") else "ROC",
              xlabel="FPR", ylabel="TPR")
    ax[0].legend()
    p_, rc_, _ = precision_recall_curve(y, anomaly_score)
    ax[1].plot(rc_, p_, label=f"AP={r['pr_auc']:.3f}")
    ax[1].set(title="Précision / Rappel", xlabel="Rappel", ylabel="Précision")
    ax[1].legend()
    ax[2].hist(s[y == 0], bins=60, alpha=0.7, label="normal", density=True)
    ax[2].hist(s[y == 1], bins=30, alpha=0.7, label="anomalie", density=True)
    ax[2].axvline(threshold, color="r", ls="--", label="seuil")
    ax[2].set(title="Scores (bas = atypique)", xlabel="decision_function")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(rep / "evaluation.png", dpi=130)
    print(f"Rapport -> {rep / 'metrics.json'} et {rep / 'evaluation.png'}")


if __name__ == "__main__":
    main()

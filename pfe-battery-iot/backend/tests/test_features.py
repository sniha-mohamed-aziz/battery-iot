from collections import deque

import numpy as np
import pandas as pd
import pytest

from app.features import FEATURE_NAMES, HORIZON_S, compute_features_frame, live_features, push_history


def make_df(dt=7.0, noise=0.01, seed=1, length=400.0):
    rng = np.random.default_rng(seed)
    rows = []
    for cyc in (1, 2):
        t = np.arange(0, length, dt)
        rows.append(pd.DataFrame({
            "battery_id": "B", "cycle": cyc, "time_s": t,
            "voltage": 4.0 - 0.003 * t + rng.normal(0, noise, t.size),
            "current": -1.5 + rng.normal(0, 0.02, t.size),
            "temperature": 25 + 0.02 * t + rng.normal(0, 0.1, t.size)}))
    return pd.concat(rows, ignore_index=True)


def replay_live(sub: pd.DataFrame) -> list[dict]:
    history: deque = deque()
    out = []
    for _, row in sub.iterrows():
        cur = {"t_s": row["time_s"], "voltage": row["voltage"], "current": row["current"],
               "temperature": row["temperature"]}
        out.append(live_features(cur, history))
        assert push_history(history, cur)
    return out


@pytest.mark.parametrize("dt", [2.0, 7.0, 10.0, 31.0])
def test_live_and_offline_features_are_identical(dt):
    """Pas de training/serving skew : le calcul temps réel == le calcul vectorisé de l'entraînement."""
    off = compute_features_frame(make_df(dt=dt))
    for cyc in (1, 2):
        sub = off[off["cycle"] == cyc].reset_index(drop=True)
        live = replay_live(sub)
        for k, row in sub.iterrows():
            for name in FEATURE_NAMES:
                assert live[k][name] == pytest.approx(row[name], rel=1e-9, abs=1e-12), (dt, cyc, k, name)


def test_history_stays_bounded():
    history: deque = deque()
    for k in range(5000):
        push_history(history, {"t_s": k * 1.0, "voltage": 3.7, "current": -1.0, "temperature": 25.0})
    assert len(history) <= HORIZON_S + 2


def test_slopes_do_not_depend_on_sampling_rate():
    """Le défaut constaté en test réel : la même physique échantillonnée à 2 s ou 10 s doit donner
    des pentes de même ordre de grandeur (sinon un modèle entraîné à 10 s déclarerait tout anormal à 2 s)."""
    std = {}
    for dt in (2.0, 10.0):
        f = compute_features_frame(make_df(dt=dt, noise=0.004, length=1500.0))
        f = f[f["time_s"] > 2 * HORIZON_S]
        std[dt] = f["dv_dt"].std()
    assert std[2.0] / std[10.0] < 2.0 and std[10.0] / std[2.0] < 2.0, std


def test_no_slope_across_cycle_boundary_or_warmup():
    off = compute_features_frame(make_df())
    warm = off[off["time_s"] < HORIZON_S]
    assert (warm[["dv_dt", "di_dt", "dtemp_dt"]] == 0).all().all()
    assert (off.groupby("cycle").head(1)[["dv_dt", "di_dt", "dtemp_dt"]] == 0).all().all()


def test_step_change_is_visible_in_slope():
    h: deque = deque()
    for k in range(40):
        c = {"t_s": float(k), "voltage": 3.7, "current": -1.0, "temperature": 25.0}
        live_features(c, h)
        push_history(h, c)
    f = live_features({"t_s": 40.0, "voltage": 3.7, "current": -1.0, "temperature": 43.0}, h)
    assert f["dtemp_dt"] == pytest.approx(18.0 / HORIZON_S, rel=0.05)


def test_missing_sensor_gives_none():
    assert live_features({"t_s": 10.0, "voltage": 3.7, "current": None, "temperature": 25.0}, []) is None


def test_missing_columns_raise():
    with pytest.raises(ValueError):
        compute_features_frame(pd.DataFrame({"voltage": [1.0]}))


def test_gap_in_data_zeroes_slope():
    history = deque([{"t_s": 0.0, "voltage": 4.0, "current": -1.0, "temperature": 25.0}])
    cur = {"t_s": 5000.0, "voltage": 3.0, "current": -1.0, "temperature": 25.0}
    assert live_features(cur, history)["dv_dt"] == 0.0


def test_out_of_order_sample_not_added():
    h: deque = deque()
    assert push_history(h, {"t_s": 10.0, "voltage": 1, "current": 1, "temperature": 1})
    assert not push_history(h, {"t_s": 5.0, "voltage": 1, "current": 1, "temperature": 1})
    assert not push_history(h, {"t_s": 10.0, "voltage": 1, "current": 1, "temperature": 1})
    assert len(h) == 1

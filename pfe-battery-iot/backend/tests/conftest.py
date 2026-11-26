import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ml"))

from app.config import Settings  # noqa: E402
from app.features import FEATURE_NAMES, compute_features_frame  # noqa: E402
from app.main import create_app  # noqa: E402
import generate_synthetic as gs  # noqa: E402

API_KEY = "test-key"
HEADERS = {"X-API-Key": API_KEY}


class FakeClock:
    def __init__(self, t: float = 1_800_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


def train_bundle(path: Path) -> None:
    """Petit modèle entraîné sur des cycles synthétiques propres (mêmes features que la prod)."""
    rng = np.random.default_rng(0)
    frames = []
    for b in range(3):
        for c in range(1, 11):
            df = gs.simulate_cycle(rng, c, 0.003, 10.0, 1.5, 25.0)
            df.insert(0, "cycle", c)
            df.insert(0, "battery_id", f"T{b}")
            frames.append(df)
    feats = compute_features_frame(pd.concat(frames, ignore_index=True))
    X = feats[FEATURE_NAMES].to_numpy()
    scaler = StandardScaler().fit(X)
    model = IsolationForest(n_estimators=100, random_state=0).fit(scaler.transform(X))
    thr = float(np.quantile(model.decision_function(scaler.transform(X)), 0.01))
    joblib.dump({"model": model, "scaler": scaler, "feature_names": FEATURE_NAMES,
                 "threshold": thr, "meta": {"test": True}}, path)


@pytest.fixture(scope="session")
def model_path(tmp_path_factory) -> Path:
    p = tmp_path_factory.mktemp("model") / "m.joblib"
    train_bundle(p)
    return p


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def _client(tmp_path, clock, model_file: str) -> TestClient:
    s = Settings(api_key=API_KEY, db_path=str(tmp_path / "t.sqlite3"), model_path=model_file,
                 offline_after_s=15.0, alert_cooldown_s=10.0)
    return TestClient(create_app(s, clock=clock))


@pytest.fixture
def client(tmp_path, clock, model_path) -> TestClient:
    with _client(tmp_path, clock, str(model_path)) as c:
        yield c


@pytest.fixture
def client_nomodel(tmp_path, clock) -> TestClient:
    with _client(tmp_path, clock, str(tmp_path / "absent.joblib")) as c:
        yield c


def reading(seq=0, **kw):
    base = {"device_id": "dev1", "seq": seq, "ts_ms": seq * 2000, "voltage": 3.7, "current": -1.5,
            "temperature": 27.0}
    base.update(kw)
    return base

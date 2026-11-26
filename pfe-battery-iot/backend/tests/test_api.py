import joblib
import pytest

from conftest import HEADERS, reading


def post(c, payload, headers=HEADERS):
    return c.post("/api/readings", json=payload, headers=headers)


# ------------------------------------------------------------------- auth
def test_missing_api_key_rejected(client):
    assert post(client, reading(), headers={}).status_code == 401


def test_wrong_api_key_rejected(client):
    assert post(client, reading(), headers={"X-API-Key": "nope"}).status_code == 401


def test_read_endpoints_need_no_key_but_model_reload_does(client):
    assert client.get("/api/health").status_code == 200
    assert client.post("/api/model/reload").status_code == 401


# ------------------------------------------------------------- validation
@pytest.mark.parametrize("patch", [
    {"voltage": -1.0}, {"voltage": 99.0}, {"temperature": -127.0}, {"temperature": 300.0},
    {"current": 1000.0}, {"device_id": "bad id!"}, {"device_id": ""}, {"seq": -1},
    {"age_ms": -5}, {"unknown_field": 1},
])
def test_invalid_payload_rejected(client, patch):
    assert post(client, reading(**patch)).status_code == 422


def test_missing_voltage_rejected(client):
    p = reading()
    del p["voltage"]
    assert post(client, p).status_code == 422


def test_valid_reading_accepted_and_latest_matches(client, clock):
    r = post(client, reading(voltage=3.71, current=-1.4, temperature=26.5))
    assert r.status_code == 201
    body = r.json()
    assert body["duplicate"] is False and body["analysis"]["ml_status"] == "ok"
    latest = client.get("/api/latest", params={"device_id": "dev1"}).json()
    assert latest["voltage"] == 3.71 and latest["temperature"] == 26.5 and latest["connected"] is True


def test_latest_404_for_unknown_device(client):
    assert client.get("/api/latest", params={"device_id": "ghost"}).status_code == 404


def test_missing_optional_sensors_accepted_ml_skipped(client):
    r = post(client, reading(current=None, temperature=None))
    assert r.status_code == 201
    a = r.json()["analysis"]
    assert a["ml_status"] == "missing_sensor" and a["score"] is None and a["anomaly"] is False


def test_no_model_falls_back_to_rules(client_nomodel):
    ok = post(client_nomodel, reading()).json()["analysis"]
    assert ok["ml_status"] == "no_model" and ok["severity"] == "ok"
    bad = post(client_nomodel, reading(seq=1, temperature=70.0)).json()["analysis"]
    assert bad["severity"] == "critical"


# ------------------------------------------------------- règles et alertes
@pytest.mark.parametrize("patch,flag", [
    ({"temperature": 70.0}, "temperature_haute"),
    ({"voltage": 2.0}, "tension_basse"),
    ({"voltage": 4.5}, "tension_haute"),
    ({"current": -9.0}, "courant_eleve"),
])
def test_rule_violation_is_critical_and_creates_alert(client, patch, flag):
    r = post(client, reading(**patch)).json()
    assert r["analysis"]["severity"] == "critical"
    assert any(f.startswith(flag) for f in r["analysis"]["rule_flags"])
    alerts = client.get("/api/alerts").json()
    assert len(alerts) == 1 and alerts[0]["kind"] == "rule" and flag in alerts[0]["message"]


def test_alert_cooldown_then_new_alert(client, clock):
    post(client, reading(seq=0, temperature=70.0))
    clock.advance(2)
    post(client, reading(seq=1, temperature=71.0))
    assert len(client.get("/api/alerts").json()) == 1          # anti-spam
    # Les 2 mesures restent bien marquées anormales dans l'historique
    rows = client.get("/api/readings", params={"device_id": "dev1"}).json()
    assert [r["anomaly"] for r in rows] == [True, True]
    clock.advance(20)
    post(client, reading(seq=2, temperature=72.0))
    assert len(client.get("/api/alerts").json()) == 2


def test_alerts_persist_across_app_restart(tmp_path, clock, model_path):
    from conftest import _client
    with _client(tmp_path, clock, str(model_path)) as c1:
        post(c1, reading(temperature=70.0))
    with _client(tmp_path, clock, str(model_path)) as c2:         # même fichier SQLite
        assert len(c2.get("/api/alerts").json()) == 1


# ------------------------------------------------------------------ modèle
def test_ml_flags_atypical_but_within_rule_limits(client, clock):
    # Séquence normale (décharge régulière), puis une chute de tension de 0.8 V : sous les règles dures
    # (tension reste > 2.8 V) mais très atypique pour le modèle.
    for k in range(6):
        post(client, reading(seq=k, voltage=3.75 - 0.002 * k, current=-1.5, temperature=27.0))
        clock.advance(10)
    normal = client.get("/api/latest", params={"device_id": "dev1"}).json()
    assert normal["severity"] == "ok"
    r = post(client, reading(seq=7, voltage=3.0, current=-4.6, temperature=45.0)).json()["analysis"]
    assert r["ml_anomaly"] is True and r["rule_flags"] == [] and r["severity"] == "warning"
    assert client.get("/api/alerts").json()[0]["kind"] == "ml"


def test_model_endpoints(client):
    info = client.get("/api/model").json()
    assert info["loaded"] is True and info["feature_names"][0] == "voltage" and "limits" in info
    assert client.post("/api/model/reload", headers=HEADERS).json()["loaded"] is True


def test_reload_rejects_model_with_wrong_features(tmp_path, clock, model_path):
    from conftest import _client
    own_copy = tmp_path / "copy.joblib"                      # copie privée : n'altère pas le fichier partagé
    own_copy.write_bytes(model_path.read_bytes())
    with _client(tmp_path, clock, str(own_copy)) as c:
        bundle = joblib.load(own_copy)
        bundle["feature_names"] = ["voltage", "current"]
        joblib.dump(bundle, own_copy)
        assert c.post("/api/model/reload", headers=HEADERS).status_code == 422
        # le modèle précédemment chargé reste actif après un rechargement refusé
        assert c.get("/api/model").json()["loaded"] is True


def test_startup_rejects_incompatible_model(tmp_path, clock, model_path):
    from conftest import _client
    bad = tmp_path / "bad.joblib"
    bundle = joblib.load(model_path)
    bundle["feature_names"] = ["voltage"]
    joblib.dump(bundle, bad)
    with pytest.raises(ValueError):
        _client(tmp_path, clock, str(bad))


# --------------------------------------------------- doublons / hors ligne
def test_duplicate_is_ignored(client):
    assert post(client, reading(seq=5)).status_code == 201
    r = post(client, reading(seq=5))
    assert r.status_code == 200 and r.json()["duplicate"] is True
    assert len(client.get("/api/readings", params={"device_id": "dev1"}).json()) == 1


def test_age_ms_backdates_buffered_reading(client, clock):
    r = post(client, reading(age_ms=60_000)).json()
    assert r["ts"] == pytest.approx(clock() - 60.0)


def test_out_of_order_reading_does_not_break_features(client, clock):
    post(client, reading(seq=1, age_ms=0))
    r = post(client, reading(seq=0, age_ms=30_000))               # mesure plus ancienne arrivant après
    assert r.status_code == 201


# -------------------------------------------------- appareils / historique
def test_device_connection_state(client, clock):
    post(client, reading())
    d = client.get("/api/devices").json()[0]
    assert d["device_id"] == "dev1" and d["connected"] is True
    clock.advance(16)
    d = client.get("/api/devices").json()[0]
    assert d["connected"] is False
    assert client.get("/api/latest", params={"device_id": "dev1"}).json()["connected"] is False


def test_history_window_limit_and_order(client, clock):
    t0 = clock()
    for k in range(10):
        post(client, reading(seq=k))
        clock.advance(1)
    all_rows = client.get("/api/readings", params={"device_id": "dev1"}).json()
    assert [r["seq"] for r in all_rows] == list(range(10))               # ordre chronologique
    last3 = client.get("/api/readings", params={"device_id": "dev1", "limit": 3}).json()
    assert [r["seq"] for r in last3] == [7, 8, 9]                        # les plus récentes
    win = client.get("/api/readings", params={"device_id": "dev1", "since": t0 + 2, "until": t0 + 4}).json()
    assert [r["seq"] for r in win] == [2, 3, 4]
    assert client.get("/api/readings", params={"device_id": "dev1", "limit": 0}).status_code == 422


def test_devices_are_isolated(client):
    post(client, reading(device_id="a", seq=0))
    post(client, reading(device_id="b", seq=0, temperature=70.0))
    assert len(client.get("/api/readings", params={"device_id": "a"}).json()) == 1
    assert [a["device_id"] for a in client.get("/api/alerts", params={"device_id": "b"}).json()] == ["b"]
    assert client.get("/api/alerts", params={"device_id": "a"}).json() == []


def test_export_csv(client):
    post(client, reading(seq=0, temperature=70.0))
    post(client, reading(seq=1, current=None))
    r = client.get("/api/export.csv", params={"device_id": "dev1"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    lines = r.text.strip().splitlines()
    assert lines[0].startswith("id,device_id,seq") and len(lines) == 3
    assert "temperature_haute" in lines[1]


def test_dashboard_and_vendor_asset_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Surveillance batterie" in r.text
    assert client.get("/static/vendor/chart.umd.js").status_code == 200

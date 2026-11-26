"""API FastAPI : réception, validation, analyse, stockage et consultation des mesures."""
from __future__ import annotations

import csv
import io
import logging
import secrets
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings
from .db import Database
from .detector import Detector
from .features import live_features, push_history
from .firebase_sink import FirebaseSink
from .schemas import ReadingIn, ReadingOut

log = logging.getLogger("battery.api")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def create_app(settings: Optional[Settings] = None, clock: Callable[[], float] = time.time) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        app.state.db.close()

    app = FastAPI(
        title="Battery IoT Monitor",
        version="1.0.0",
        description="Prototype académique de surveillance de batterie Li-ion basse tension. "
                    "Ne remplace pas un BMS certifié.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.db = Database(settings.db_path)
    app.state.detector = Detector(settings.model_path, settings.limits)
    app.state.firebase = FirebaseSink(settings.firebase_credentials, settings.firebase_db_url)

    ingest_lock = threading.Lock()
    history_by_device: dict[str, deque] = {}            # mesures récentes (pour les pentes)
    last_alert_ts: dict[tuple[str, str], float] = {}    # anti-spam des alertes

    # ------------------------------------------------------------------ auth
    def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
        if x_api_key is None or not secrets.compare_digest(
            x_api_key.encode(), settings.api_key.encode()
        ):
            raise HTTPException(status_code=401, detail="Clé API invalide ou absente (en-tête X-API-Key).")

    # ------------------------------------------------------------- ingestion
    @app.post("/api/readings", response_model=ReadingOut, status_code=201,
              dependencies=[Depends(require_api_key)])
    def post_reading(r: ReadingIn, background: BackgroundTasks, response: Response) -> ReadingOut:
        now = clock()
        ts = now - r.age_ms / 1000.0

        with ingest_lock:
            history = history_by_device.setdefault(r.device_id, deque())
            cur = {"t_s": ts, "voltage": r.voltage, "current": r.current, "temperature": r.temperature}
            feats = live_features(cur, history)
            analysis = app.state.detector.analyze(r.voltage, r.current, r.temperature, feats)

            reading_id, duplicate = app.state.db.insert_reading(
                device_id=r.device_id, seq=r.seq, ts_device_ms=r.ts_ms, ts=ts,
                voltage=r.voltage, current=r.current, temperature=r.temperature,
                score=analysis.score, ml_anomaly=analysis.ml_anomaly,
                rule_flags=analysis.rule_flags, anomaly=analysis.anomaly, severity=analysis.severity,
            )
            if duplicate:
                response.status_code = 200
                return ReadingOut(id=reading_id, duplicate=True, device_id=r.device_id, ts=ts, analysis=analysis)

            push_history(history, cur)

            new_alerts: list[dict[str, Any]] = []
            if analysis.anomaly:
                kind = "rule" if analysis.rule_flags else "ml"
                key = (r.device_id, kind)
                last = last_alert_ts.get(key)
                if last is None or abs(ts - last) >= settings.alert_cooldown_s:
                    last_alert_ts[key] = ts
                    message = "; ".join(analysis.reasons)
                    alert_id = app.state.db.insert_alert(
                        device_id=r.device_id, ts=ts, severity=analysis.severity,
                        kind=kind, message=message, reading_id=reading_id,
                    )
                    new_alerts.append({"id": alert_id, "ts": ts, "severity": analysis.severity,
                                       "kind": kind, "message": message})

        # Firebase hors du verrou et en tâche de fond : ne ralentit pas l'ESP32.
        background.add_task(
            app.state.firebase.push_reading, r.device_id,
            {"ts": ts, "voltage": r.voltage, "current": r.current, "temperature": r.temperature,
             "severity": analysis.severity, "anomaly": analysis.anomaly, "score": analysis.score},
        )
        for a in new_alerts:
            background.add_task(app.state.firebase.push_alert, r.device_id, a)

        return ReadingOut(id=reading_id, device_id=r.device_id, ts=ts, analysis=analysis)

    # ----------------------------------------------------------- consultation
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "time": clock(), "model_loaded": app.state.detector.info()["loaded"],
                "firebase": app.state.firebase.enabled}

    @app.get("/api/model")
    def model_info() -> dict[str, Any]:
        info = app.state.detector.info()
        info["limits"] = settings.limits.__dict__
        return info

    @app.post("/api/model/reload", dependencies=[Depends(require_api_key)])
    def model_reload() -> dict[str, Any]:
        try:
            app.state.detector.load()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return app.state.detector.info()

    @app.get("/api/devices")
    def devices() -> list[dict[str, Any]]:
        now = clock()
        out = []
        for d in app.state.db.devices():
            age = now - d["last_seen"]
            out.append({**d, "age_s": age, "connected": age <= settings.offline_after_s})
        return out

    @app.get("/api/latest")
    def latest(device_id: str) -> dict[str, Any]:
        row = app.state.db.latest(device_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Aucune mesure pour cet appareil.")
        age = clock() - row["ts"]
        return {**row, "age_s": age, "connected": age <= settings.offline_after_s}

    @app.get("/api/readings")
    def readings(
        device_id: str,
        since: Optional[float] = Query(default=None, description="epoch s"),
        until: Optional[float] = Query(default=None, description="epoch s"),
        limit: int = Query(default=500, ge=1, le=5000),
    ) -> list[dict[str, Any]]:
        return app.state.db.readings(device_id, since, until, limit)

    @app.get("/api/alerts")
    def alerts(
        device_id: Optional[str] = None,
        since: Optional[float] = None,
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> list[dict[str, Any]]:
        return app.state.db.alerts(device_id, since, limit)

    @app.get("/api/export.csv")
    def export_csv(device_id: str, since: Optional[float] = None, until: Optional[float] = None) -> StreamingResponse:
        cols = ["id", "device_id", "seq", "ts_device_ms", "ts", "voltage", "current", "temperature",
                "score", "ml_anomaly", "rule_flags", "anomaly", "severity"]

        def gen():
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(cols)
            yield buf.getvalue()
            for row in app.state.db.iter_readings(device_id, since, until):
                buf.seek(0)
                buf.truncate()
                row["rule_flags"] = "|".join(row["rule_flags"])
                w.writerow([row[c] for c in cols])
                yield buf.getvalue()

        return StreamingResponse(
            gen(), media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{device_id}_readings.csv"'},
        )

    # --------------------------------------------------------------- frontend
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app

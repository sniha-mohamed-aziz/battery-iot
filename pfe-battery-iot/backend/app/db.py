"""Persistance SQLite (historique des mesures et des alertes)."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterator, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id     TEXT    NOT NULL,
    seq           INTEGER NOT NULL,
    ts_device_ms  INTEGER,
    ts            REAL    NOT NULL,          -- epoch secondes (serveur, corrigé de age_ms)
    voltage       REAL    NOT NULL,
    current       REAL,
    temperature   REAL,
    score         REAL,
    ml_anomaly    INTEGER NOT NULL DEFAULT 0,
    rule_flags    TEXT    NOT NULL DEFAULT '[]',
    anomaly       INTEGER NOT NULL DEFAULT 0,
    severity      TEXT    NOT NULL DEFAULT 'ok'
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_readings_dedupe ON readings(device_id, seq, ts_device_ms);
CREATE INDEX IF NOT EXISTS ix_readings_dev_ts ON readings(device_id, ts);

CREATE TABLE IF NOT EXISTS alerts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id   TEXT NOT NULL,
    ts          REAL NOT NULL,
    severity    TEXT NOT NULL,
    kind        TEXT NOT NULL,               -- 'rule' | 'ml'
    message     TEXT NOT NULL,
    reading_id  INTEGER,
    FOREIGN KEY (reading_id) REFERENCES readings(id)
);
CREATE INDEX IF NOT EXISTS ix_alerts_ts ON alerts(ts);
"""

_READING_COLS = (
    "id, device_id, seq, ts_device_ms, ts, voltage, current, temperature, "
    "score, ml_anomaly, rule_flags, anomaly, severity"
)


def _row_to_reading(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["rule_flags"] = json.loads(d["rule_flags"])
    d["ml_anomaly"] = bool(d["ml_anomaly"])
    d["anomaly"] = bool(d["anomaly"])
    return d


class Database:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            if path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---------------------------------------------------------------- écriture
    def insert_reading(
        self,
        *,
        device_id: str,
        seq: int,
        ts_device_ms: Optional[int],
        ts: float,
        voltage: float,
        current: Optional[float],
        temperature: Optional[float],
        score: Optional[float],
        ml_anomaly: bool,
        rule_flags: list[str],
        anomaly: bool,
        severity: str,
    ) -> tuple[Optional[int], bool]:
        """Insère une mesure. Retourne (id, duplicate). Un doublon (renvoi après timeout) est ignoré.

        SQLite considère NULL != NULL dans un index UNIQUE : sans ts_ms on teste donc le doublon à la main.
        """
        with self._lock:
            if ts_device_ms is None:
                dup = self._conn.execute(
                    "SELECT id FROM readings WHERE device_id=? AND seq=? AND ts_device_ms IS NULL AND ts=?",
                    (device_id, seq, ts),
                ).fetchone()
                if dup:
                    return int(dup["id"]), True
            try:
                cur = self._conn.execute(
                    "INSERT INTO readings (device_id, seq, ts_device_ms, ts, voltage, current, temperature,"
                    " score, ml_anomaly, rule_flags, anomaly, severity) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (device_id, seq, ts_device_ms, ts, voltage, current, temperature, score,
                     int(ml_anomaly), json.dumps(rule_flags), int(anomaly), severity),
                )
            except sqlite3.IntegrityError:
                row = self._conn.execute(
                    "SELECT id FROM readings WHERE device_id=? AND seq=? AND ts_device_ms=?",
                    (device_id, seq, ts_device_ms),
                ).fetchone()
                return (int(row["id"]) if row else None), True
            self._conn.commit()
            return int(cur.lastrowid), False

    def insert_alert(self, *, device_id: str, ts: float, severity: str, kind: str,
                     message: str, reading_id: Optional[int]) -> int:
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO alerts (device_id, ts, severity, kind, message, reading_id) VALUES (?,?,?,?,?,?)",
                (device_id, ts, severity, kind, message, reading_id),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    # ----------------------------------------------------------------- lecture
    def latest(self, device_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {_READING_COLS} FROM readings WHERE device_id=? ORDER BY ts DESC, id DESC LIMIT 1",
                (device_id,),
            ).fetchone()
        return _row_to_reading(row) if row else None

    def readings(self, device_id: str, since: Optional[float], until: Optional[float],
                 limit: int) -> list[dict[str, Any]]:
        """Les `limit` mesures les plus récentes de la fenêtre, renvoyées par ordre chronologique."""
        sql = f"SELECT {_READING_COLS} FROM readings WHERE device_id=?"
        args: list[Any] = [device_id]
        if since is not None:
            sql += " AND ts>=?"
            args.append(since)
        if until is not None:
            sql += " AND ts<=?"
            args.append(until)
        sql += " ORDER BY ts DESC, id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [_row_to_reading(r) for r in reversed(rows)]

    def iter_readings(self, device_id: str, since: Optional[float],
                      until: Optional[float]) -> Iterator[dict[str, Any]]:
        sql = f"SELECT {_READING_COLS} FROM readings WHERE device_id=?"
        args: list[Any] = [device_id]
        if since is not None:
            sql += " AND ts>=?"
            args.append(since)
        if until is not None:
            sql += " AND ts<=?"
            args.append(until)
        sql += " ORDER BY ts ASC, id ASC"
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        for r in rows:
            yield _row_to_reading(r)

    def alerts(self, device_id: Optional[str], since: Optional[float], limit: int) -> list[dict[str, Any]]:
        sql = "SELECT id, device_id, ts, severity, kind, message, reading_id FROM alerts WHERE 1=1"
        args: list[Any] = []
        if device_id:
            sql += " AND device_id=?"
            args.append(device_id)
        if since is not None:
            sql += " AND ts>=?"
            args.append(since)
        sql += " ORDER BY ts DESC, id DESC LIMIT ?"
        args.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def devices(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT device_id, MAX(ts) AS last_seen, COUNT(*) AS n_readings, "
                "SUM(anomaly) AS n_anomalies FROM readings GROUP BY device_id ORDER BY device_id"
            ).fetchall()
        return [{**dict(r), "n_anomalies": int(r["n_anomalies"] or 0)} for r in rows]

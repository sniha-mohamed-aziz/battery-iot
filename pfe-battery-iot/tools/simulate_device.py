"""Simulateur d'ESP32 : envoie des mesures réalistes à l'API (démo/tests sans matériel).

Modes d'anomalie injectables à intervalles réguliers pour démontrer les alertes :
    --anomaly temp_spike | voltage_drop | current_surge | over_temp | none

    python simulate_device.py --url http://localhost:8000 --api-key change-me \\
        --device-id esp32-sim --period 1 --anomaly temp_spike --anomaly-every 30
Ctrl+C pour arrêter. Utilise uniquement la bibliothèque standard (urllib).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
import urllib.error
import urllib.request


def post(url: str, api_key: str, payload: dict) -> tuple[int, dict | str]:
    req = urllib.request.Request(
        url.rstrip("/") + "/api/readings", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-API-Key": api_key}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")
    except urllib.error.URLError as e:
        return 0, str(e.reason)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--api-key", default="change-me")
    ap.add_argument("--device-id", default="esp32-sim")
    ap.add_argument("--period", type=float, default=2.0, help="secondes entre deux mesures")
    ap.add_argument("--count", type=int, default=0, help="nombre de mesures (0 = infini)")
    ap.add_argument("--anomaly", default="none",
                    choices=["none", "temp_spike", "voltage_drop", "current_surge", "over_temp"])
    ap.add_argument("--anomaly-every", type=int, default=40, help="une anomalie toutes les N mesures")
    ap.add_argument("--anomaly-len", type=int, default=4)
    ap.add_argument("--discharge-minutes", type=float, default=50.0, help="durée d'une décharge complète")
    a = ap.parse_args()

    t0 = time.monotonic()
    seq = 0
    while a.count == 0 or seq < a.count:
        t = time.monotonic() - t0
        soc = max(0.02, 1.0 - (t / (a.discharge_minutes * 60.0)) % 1.0)
        current = -1.5 + random.gauss(0, 0.01)
        voltage = 3.0 + 1.15 * soc ** 0.6 + 0.12 * soc + current * 0.08 + random.gauss(0, 0.004)
        temp = 25.0 + 8.0 * (1 - soc) ** 1.3 + random.gauss(0, 0.15) + 0.3 * math.sin(t / 30)

        in_anomaly = a.anomaly != "none" and seq % a.anomaly_every < a.anomaly_len and seq >= a.anomaly_every
        if in_anomaly:
            if a.anomaly == "temp_spike":
                temp += 18.0
            elif a.anomaly == "over_temp":
                temp = 62.0
            elif a.anomaly == "voltage_drop":
                voltage -= 0.5
            elif a.anomaly == "current_surge":
                current *= 3.2

        payload = {"device_id": a.device_id, "seq": seq, "ts_ms": int(t * 1000), "age_ms": 0,
                   "voltage": round(voltage, 4), "current": round(current, 4), "temperature": round(temp, 3)}
        code, body = post(a.url, a.api_key, payload)
        if code in (200, 201) and isinstance(body, dict):
            an = body["analysis"]
            print(f"#{seq:04d} V={voltage:.3f} I={current:.3f} T={temp:.1f} -> {an['severity']:8s} "
                  f"score={an['score']} {'[ANOMALIE INJECTÉE]' if in_anomaly else ''} {an['reasons'] or ''}")
        else:
            print(f"#{seq:04d} ÉCHEC code={code} {body}")
        seq += 1
        time.sleep(a.period)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nArrêt.")

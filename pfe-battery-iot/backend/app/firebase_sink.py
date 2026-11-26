"""Publication optionnelle vers Firebase Realtime Database (état courant + alertes).

Activée seulement si FIREBASE_CREDENTIALS et FIREBASE_DB_URL sont définies.
L'historique de référence reste SQLite : une panne Firebase ne doit jamais faire
perdre une mesure ni bloquer l'API. Les erreurs sont donc journalisées, jamais levées.

Structure écrite :
    /devices/<device_id>/latest          dernière mesure + analyse
    /devices/<device_id>/alerts/<push>   alertes (append-only)
"""
from __future__ import annotations

import logging
from typing import Any, Optional

log = logging.getLogger("battery.firebase")


class FirebaseSink:
    def __init__(self, credentials_path: str, db_url: str):
        self.enabled = False
        self._db: Any = None
        if not credentials_path or not db_url:
            log.info("Firebase désactivé (FIREBASE_CREDENTIALS / FIREBASE_DB_URL non définies).")
            return
        try:
            import firebase_admin  # import tardif : dépendance optionnelle
            from firebase_admin import credentials, db

            if not firebase_admin._apps:
                cred = credentials.Certificate(credentials_path)
                firebase_admin.initialize_app(cred, {"databaseURL": db_url})
            self._db = db
            self.enabled = True
            log.info("Firebase activé : %s", db_url)
        except Exception:  # noqa: BLE001 - on veut tout capturer, l'API doit démarrer quand même
            log.exception("Initialisation Firebase impossible : l'API continue sans Firebase.")

    def push_reading(self, device_id: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        try:
            self._db.reference(f"/devices/{device_id}/latest").set(payload)
        except Exception:  # noqa: BLE001
            log.exception("Échec écriture Firebase (latest) pour %s", device_id)

    def push_alert(self, device_id: str, payload: dict[str, Any]) -> Optional[str]:
        if not self.enabled:
            return None
        try:
            ref = self._db.reference(f"/devices/{device_id}/alerts").push(payload)
            return str(ref.key)
        except Exception:  # noqa: BLE001
            log.exception("Échec écriture Firebase (alert) pour %s", device_id)
            return None

# Surveillance IoT de batterie Li-ion (PFE) — ESP32 · FastAPI · Isolation Forest · Dashboard

Prototype académique **basse tension**. Il ne remplace pas un BMS et ne doit jamais être relié à une batterie
de traction. Les alertes sont informatives.

```
ESP32 (INA219 + DS18B20) ──HTTP JSON──▶ FastAPI ──▶ SQLite (historique, alertes)
        tampon hors ligne                  │  ├─▶ règles dures + Isolation Forest
                                           │  └─▶ Firebase RTDB (optionnel, miroir état courant + alertes)
                                           └─▶ Dashboard web (servi par FastAPI, /)
```

## Contenu

| Dossier | Rôle |
|---|---|
| `backend/` | API FastAPI, détecteur, SQLite, sink Firebase, dashboard (`static/`), tests |
| `ml/` | préparation de dataset, entraînement/évaluation, comparaison dataset ↔ prototype |
| `firmware/battery_monitor/` | firmware ESP32 (Arduino) |
| `tools/simulate_device.py` | simulateur d'ESP32 pour démontrer sans matériel |

## Démarrage rapide (sans matériel)

```bash
python -m venv .venv && source .venv/bin/activate       # Windows : .venv\Scripts\activate
pip install -r backend/requirements.txt

# 1. Données SYNTHÉTIQUES (pour tester la chaîne uniquement) -> modèle
cd ml
python generate_synthetic.py --out data/synthetic_raw.csv
python prepare_dataset.py csv --input data/synthetic_raw.csv --output data/clean.csv \
    --battery-col battery_id --cycle-col cycle --map time_s=time_s voltage=voltage current=current temperature=temperature
python train_eval.py --data data/clean.csv --report-dir reports      # écrit backend/models/isolation_forest.joblib

# 2. Serveur
cd ../backend
cp .env.example .env            # puis changez API_KEY
python run.py                   # http://localhost:8000  (doc API : /docs)

# 3. Un faux ESP32 (autre terminal)
python tools/simulate_device.py --api-key <votre clé> --period 2 --anomaly over_temp --anomaly-every 40
```

Tests : `cd backend && python -m pytest` (48 tests : API, validation, alertes, doublons, hors ligne, modèle,
cohérence des features entraînement/temps réel).

## Matériel et câblage (budget ≈ 110–205 DT, voir cahier des charges §10)

* **INA219** (mesure tension + courant) : batterie **+** → `VIN+` ; `VIN-` → **+** de la charge ; **−** de la charge →
  **−** de la batterie ; `GND` INA219 ↔ `GND` ESP32 ; `VCC` → 3,3 V ; `SDA` → GPIO 21 ; `SCL` → GPIO 22.
  Limite du module : **26 V** sur VIN±. Plage configurée : 32 V / 2 A (`setCalibration_32V_2A`) ; au-delà de 2 A,
  changez la calibration. Mettez un **fusible** sur la ligne batterie.
* **DS18B20** : `VCC` 3,3 V, `GND`, data → GPIO 4 avec résistance **4,7 kΩ** vers 3,3 V. Collez la sonde sur la cellule.
* Batterie : cellule/pack Li-ion **basse tension protégé** (PCM/BMS intégré), charge adaptée (résistance de
  puissance ou charge DC dimensionnée). Pas de tests destructifs ni de surchauffe.
* Signe du courant : la dataset NASA utilise « décharge = négatif ». Le firmware applique `CURRENT_SIGN = -1`
  (`config.h`). **Vérifiez le signe de votre dataset** et mettez `1` si elle suit l'autre convention.

### Firmware

1. Arduino IDE + carte ESP32 ; bibliothèques : *ArduinoJson ≥ 7*, *Adafruit INA219*, *OneWire*, *DallasTemperature*.
2. Copiez `config.example.h` → `config.h` (ignoré par Git) : Wi-Fi, `SERVER_URL`, `API_KEY`, `DEVICE_ID`.
3. Téléversez, ouvrez le moniteur série à 115200 bauds.

Comportement : échantillonnage toutes les 2 s ; tampon de 120 mesures en RAM si Wi-Fi/serveur indisponibles
(la mesure garde son âge : `age_ms`, donc l'horodatage serveur reste correct après reconnexion) ; ré-essai
exponentiel ; capteur de température absent → champ omis, INA219 absent → pas d'envoi + ré-essai périodique ;
mesure rejetée par le serveur (422) → abandonnée ; clé API refusée (401) → conservée ; redémarrage après 15 min
hors ligne. HTTPS possible (`SERVER_USE_TLS 1` + certificat racine), refusé à la compilation sans certificat.

## API

| Méthode | Route | Auth | Rôle |
|---|---|---|---|
| POST | `/api/readings` | `X-API-Key` | reçoit une mesure, la valide, l'analyse, la stocke |
| GET | `/api/latest?device_id=` | – | dernière mesure + état de connexion |
| GET | `/api/readings?device_id=&since=&until=&limit=` | – | historique (epoch s) |
| GET | `/api/alerts?device_id=&since=&limit=` | – | alertes persistées |
| GET | `/api/devices` | – | appareils, dernier signal, `connected` (déconnecté après 15 s) |
| GET | `/api/export.csv?device_id=` | – | export CSV |
| GET | `/api/model` · POST `/api/model/reload` | – · clé | état du modèle · rechargement après ré-entraînement |

Corps de `POST /api/readings` :
`{"device_id":"esp32-01","seq":12,"ts_ms":24000,"age_ms":0,"voltage":3.71,"current":-1.5,"temperature":26.4}`
(`current` et `temperature` peuvent être `null`). Un doublon (`device_id`,`seq`,`ts_ms`) renvoie 200 `duplicate:true`.

Les routes de lecture sont ouvertes (réseau local de démonstration). Pour une exposition réseau réelle, placez le
serveur derrière un proxy HTTPS avec authentification.

## Détection d'anomalies

Deux couches complémentaires :

1. **Règles dures** (seuils fixes configurables, `.env`) → sévérité *critical*. Toujours actives, y compris sans
   modèle ou sans capteur de courant/température.
2. **Isolation Forest** (scikit-learn, non réécrit) sur 7 variables : tension, courant, température, puissance et
   pentes (V/s, A/s, °C/s) calculées sur une **fenêtre fixe de 30 s** → sévérité *warning*. Non appliqué si un
   capteur manque (`ml_status: missing_sensor`).

Les pentes sur fenêtre fixe sont un choix de conception issu d'un test réel : avec des dérivées
« échantillon à échantillon », un modèle entraîné sur des données à 10 s signalait **100 % des mesures** d'un
ESP32 échantillonnant à 1–2 s. Le calcul des variables est partagé entre entraînement et production
(`backend/app/features.py`) et un test vérifie qu'ils donnent des valeurs identiques.

### Protocole d'évaluation (`ml/train_eval.py`)

* Découpage **par batterie** (aucune batterie de test vue à l'entraînement).
* Apprentissage non supervisé ; seuil = quantile 1 % des scores d'entraînement, fixé sans regarder le test.
* Mesures : (1) taux de fausses alertes sur test propre ; (2) précision/rappel/F1/ROC-AUC/PR-AUC avec anomalies
  **artificielles injectées** (pic de température, chute de tension, surcourant) — ou avec la colonne `label` si
  votre dataset en contient ; (3) comparaison avec les règles seules.
* Rapport : `ml/reports/metrics.json` et `evaluation.png`.

Résultats sur les **données synthétiques** (6 batteries × 40 cycles) — ils valident la chaîne, **pas** la méthode
sur de vraies batteries :

| | fausses alertes (test propre) | ROC-AUC | rappel à seuil 1 % |
|---|---|---|---|
| Isolation Forest | 0,8 % | 0,93 | 19 % (chute de tension 33 %, surcourant 17 %, pic de température 7 %) |
| Règles seules | 0 % | – | 16 % |
| Règles + ML | 0,8 % | – | 30 % |

À retenir pour le rapport : Isolation Forest sépare correctement les scores (AUC 0,93) mais, à un seuil prudent
(1 % de fausses alertes), détecte peu d'anomalies modérées. Il complète les règles sans les remplacer. Ne publiez
jamais de « précision » sans vérité terrain ; présentez-le comme une détection non supervisée.

### Utiliser une vraie dataset

```bash
# NASA PCoE (B0005.mat, ...) : décharges uniquement
python prepare_dataset.py nasa-mat --input B0005.mat --output data/clean.csv --mode discharge
python prepare_dataset.py nasa-mat --input B0006.mat --output data/clean.csv --mode discharge --append
# CALCE / autre CSV : indiquez la correspondance des colonnes et les unités
python prepare_dataset.py csv --input cs2_35.csv --output data/clean.csv --battery-id CS2_35 \
    --cycle-col Cycle_Index --map time_s='Test_Time(s)' voltage='Voltage(V)' current='Current(A)' temperature=Temperature
python train_eval.py --data data/clean.csv --report-dir reports
```

Documentez source, version, licence et unités (cahier des charges §7). Le script supprime et compte les valeurs
manquantes, hors plage physique, doublons et cycles trop courts.

### Avant d'utiliser le modèle sur le prototype

Exportez quelques minutes de fonctionnement normal puis comparez :

```bash
curl "http://localhost:8000/api/export.csv?device_id=esp32-01" -o live.csv
python ml/compare_distributions.py --dataset ml/data/clean.csv --live live.csv
```

Si le test KS signale une forte divergence (cas probable : autre chimie, autre plage de tension, autre courant),
**ré-entraînez sur des mesures du prototype en fonctionnement normal** ou n'utilisez que les règles. Pour
ré-entraîner : convertissez le CSV exporté au format `battery_id,cycle,time_s,voltage,current,temperature`, lancez
`train_eval.py`, puis `POST /api/model/reload`.

## Firebase (optionnel)

`pip install firebase-admin`, créez une Realtime Database et un compte de service, puis dans `.env` :
`FIREBASE_CREDENTIALS=/chemin/serviceAccountKey.json` et `FIREBASE_DB_URL=https://…firebasedatabase.app`.
Écrit `/devices/<id>/latest` et `/devices/<id>/alerts/<push>` en tâche de fond. Une panne Firebase est journalisée
mais ne bloque jamais l'API ni la sauvegarde SQLite. **Ne commitez jamais** le fichier de compte de service.

## Ce qui est vérifié, et ce qui ne l'est pas

Vérifié ici : 48 tests automatisés ; serveur réel + simulateur (réception, 401, 422, alertes de règle, anti-spam,
état de connexion, export CSV) ; dashboard chargé dans un navigateur (courbes, alertes, sélection de période, état
de connexion, aucune erreur JS) ; pipeline ML complet sur données synthétiques ; chargeur NASA `.mat` sur un
fichier de même structure construit par le script de test.

**Non vérifié** (pas de matériel ni d'accès réseau pour cela) : compilation et exécution du firmware sur un vrai
ESP32 (code relu mais jamais compilé), connexion à un vrai projet Firebase, chargeur `.mat` sur un fichier NASA
réel, et toute performance sur une dataset publique réelle. Faites ces vérifications tôt.

## Décisions prises (à valider avec l'encadrant, cahier des charges §14)

* HTTP (pas MQTT) : plus simple, suffisant pour 1 mesure / 2 s.
* SQLite pour l'historique ; Firebase RTDB en miroir optionnel de l'état courant et des alertes.
* Dashboard : page web légère servie par FastAPI qui interroge l'API toutes les 2 s (pas de React, pas de SDK
  Firebase côté navigateur). Remplaçable par React sans toucher au backend.
* Pas de SOH/RUL : hors périmètre (§4.2).

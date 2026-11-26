// Copier ce fichier en "config.h" (même dossier) et adapter. config.h est ignoré par Git :
// ne commitez JAMAIS vos identifiants Wi-Fi ni votre clé API.
#pragma once

// ---- Réseau --------------------------------------------------------------
#define WIFI_SSID        "Tunisie_Telecom-2.4G-BA0B"
#define WIFI_PASSWORD    "W45e536f18"

// URL complète de l'endpoint. En LAN : "http://192.168.1.50:8000/api/readings".
// Pour https://..., mettre SERVER_USE_TLS à 1 ET fournir SERVER_ROOT_CA (certificat racine PEM).
#define SERVER_URL       "http://192.168.1.50:8000/api/readings"
#define SERVER_USE_TLS   0
// #define SERVER_ROOT_CA "-----BEGIN CERTIFICATE-----\n...\n-----END CERTIFICATE-----\n"
#define API_KEY          "aziz2004"

// ---- Identité ------------------------------------------------------------
#define DEVICE_ID        "esp32-01"     // [A-Za-z0-9_-], 1 à 40 caractères

// ---- Mesure --------------------------------------------------------------
#define SAMPLE_PERIOD_MS 2000UL         // période d'échantillonnage
#define PIN_ONEWIRE      4              // DS18B20 : data + résistance 4,7 kΩ vers 3,3 V
#define PIN_SDA          21             // INA219
#define PIN_SCL          22

// Convention de signe de la dataset d'entraînement (NASA : décharge = courant négatif).
// Avec la batterie sur VIN+ et la charge sur VIN-, l'INA219 lit un courant positif en décharge :
// -1 inverse le signe pour respecter la convention. Mettre 1 si votre dataset utilise l'inverse.
#define CURRENT_SIGN     (-1)

// ---- Robustesse ----------------------------------------------------------
#define BUFFER_SIZE      120            // mesures gardées en RAM si le Wi-Fi/serveur est indisponible
#define HTTP_TIMEOUT_MS  4000
#define MAX_SEND_PER_LOOP 5             // vide le tampon par petits paquets sans bloquer l'échantillonnage
#define WIFI_RETRY_MS    10000UL
#define REBOOT_IF_OFFLINE_MS (15UL * 60UL * 1000UL)  // redémarre si hors ligne trop longtemps

/*
 * Battery monitor - ESP32 (Arduino core 2.x / 3.x)
 *
 * Lit tension + courant (INA219) et température (DS18B20), met les mesures en file d'attente
 * (tampon circulaire) et les envoie en HTTP(S) JSON au serveur FastAPI.
 *
 * Bibliothèques (Gestionnaire de bibliothèques Arduino) :
 *   - ArduinoJson            >= 7.0   (Benoit Blanchon)
 *   - Adafruit INA219        >= 1.2
 *   - OneWire                >= 2.3
 *   - DallasTemperature      >= 3.9
 *
 * SÉCURITÉ : prototype BASSE TENSION uniquement. L'INA219 supporte 26 V max sur VIN+/VIN-.
 * Ne jamais raccorder une batterie de traction de véhicule. Voir README pour le câblage.
 */
#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <Wire.h>
#include <Adafruit_INA219.h>
#include <OneWire.h>
#include <DallasTemperature.h>

#if __has_include("config.h")
#include "config.h"
#else
#error "config.h manquant : copiez config.example.h en config.h et renseignez vos valeurs."
#endif

#if SERVER_USE_TLS
#include <WiFiClientSecure.h>
#ifndef SERVER_ROOT_CA
#error "SERVER_USE_TLS=1 exige SERVER_ROOT_CA (certificat racine PEM) dans config.h."
#endif
#endif

// ------------------------------------------------------------------ types
struct Sample {
  uint32_t seq;
  uint32_t tsMs;      // millis() à la mesure
  float voltage;      // V
  float current;      // A
  float temperature;  // °C
  bool hasCurrent;
  bool hasTemperature;
};

// ---------------------------------------------------------------- globals
static Adafruit_INA219 ina219;
static OneWire oneWire(PIN_ONEWIRE);
static DallasTemperature tempSensor(&oneWire);

static bool inaOk = false;
static bool tempOk = false;

static Sample ring[BUFFER_SIZE];
static size_t ringHead = 0;   // index du plus ancien
static size_t ringCount = 0;
static uint32_t droppedOverflow = 0;

static uint32_t seqCounter = 0;
static uint32_t lastSampleMs = 0;
static uint32_t lastWifiAttemptMs = 0;
static uint32_t lastOnlineMs = 0;
static uint32_t lastInaRetryMs = 0;
static uint32_t nextSendAllowedMs = 0;
static uint8_t sendFailures = 0;

// ------------------------------------------------------------------- ring
static void ringPush(const Sample &s) {
  if (ringCount == BUFFER_SIZE) {  // plein : on écrase la plus ancienne
    ringHead = (ringHead + 1) % BUFFER_SIZE;
    ringCount--;
    droppedOverflow++;
  }
  ring[(ringHead + ringCount) % BUFFER_SIZE] = s;
  ringCount++;
}

static const Sample &ringFront() { return ring[ringHead]; }

static void ringPop() {
  if (ringCount == 0) return;
  ringHead = (ringHead + 1) % BUFFER_SIZE;
  ringCount--;
}

// ---------------------------------------------------------------- capteurs
static bool initIna() {
  if (!ina219.begin()) return false;
  ina219.setCalibration_32V_2A();  // plage 32 V / 2 A. Adapter si le courant dépasse 2 A.
  return true;
}

static bool readSample(Sample &out) {
  if (!inaOk) return false;  // sans tension, la mesure est inutilisable (champ obligatoire côté serveur)

  float busV = ina219.getBusVoltage_V();
  float shuntMv = ina219.getShuntVoltage_mV();
  float currentMa = ina219.getCurrent_mA();
  float v = busV + shuntMv / 1000.0f;  // tension côté batterie (VIN+)
  if (isnan(v) || isnan(currentMa) || v < 0.0f || v > 60.0f) {
    Serial.println(F("[sensor] INA219: valeur invalide, mesure ignorée"));
    return false;
  }

  out.seq = seqCounter++;
  out.tsMs = millis();
  out.voltage = v;
  out.current = (currentMa / 1000.0f) * (float)CURRENT_SIGN;
  out.hasCurrent = true;

  out.hasTemperature = false;
  out.temperature = 0.0f;
  if (tempOk) {
    tempSensor.requestTemperatures();
    float t = tempSensor.getTempCByIndex(0);
    // -127 = capteur débranché ; 85 = valeur par défaut au reset (lecture non terminée)
    if (t != DEVICE_DISCONNECTED_C && t != 85.0f && t > -40.0f && t < 125.0f) {
      out.temperature = t;
      out.hasTemperature = true;
    } else {
      Serial.println(F("[sensor] DS18B20: lecture invalide, température omise"));
    }
  }
  return true;
}

// ------------------------------------------------------------------- Wi-Fi
static void wifiService() {
  uint32_t now = millis();
  if (WiFi.status() == WL_CONNECTED) {
    lastOnlineMs = now;
    return;
  }
  if (now - lastWifiAttemptMs >= WIFI_RETRY_MS) {
    lastWifiAttemptMs = now;
    Serial.println(F("[wifi] (re)connexion..."));
    WiFi.disconnect();
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  }
  if (now - lastOnlineMs >= REBOOT_IF_OFFLINE_MS) {
    Serial.println(F("[wifi] hors ligne trop longtemps, redémarrage"));
    delay(100);
    ESP.restart();
  }
}

// -------------------------------------------------------------------- HTTP
// Retourne : 1 = livré (ou rejeté définitivement, à retirer du tampon), 0 = à réessayer plus tard.
static int sendSample(const Sample &s) {
  JsonDocument doc;
  doc["device_id"] = DEVICE_ID;
  doc["seq"] = s.seq;
  doc["ts_ms"] = s.tsMs;
  doc["age_ms"] = (uint32_t)(millis() - s.tsMs);  // ancienneté : correct même pour les mesures bufferisées
  doc["voltage"] = s.voltage;
  if (s.hasCurrent) doc["current"] = s.current; else doc["current"] = nullptr;
  if (s.hasTemperature) doc["temperature"] = s.temperature; else doc["temperature"] = nullptr;

  String body;
  serializeJson(doc, body);

  HTTPClient http;
  http.setTimeout(HTTP_TIMEOUT_MS);
  http.setConnectTimeout(HTTP_TIMEOUT_MS);

#if SERVER_USE_TLS
  WiFiClientSecure client;
  client.setCACert(SERVER_ROOT_CA);
  bool begun = http.begin(client, SERVER_URL);
#else
  WiFiClient client;
  bool begun = http.begin(client, SERVER_URL);
#endif
  if (!begun) {
    Serial.println(F("[http] begin() a échoué (URL invalide ?)"));
    return 0;
  }
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-API-Key", API_KEY);

  int code = http.POST(body);
  http.end();

  if (code == 200 || code == 201) {
    sendFailures = 0;
    return 1;
  }
  if (code == 401) {
    Serial.println(F("[http] 401: clé API refusée par le serveur (vérifiez API_KEY). Mesure conservée."));
    return 0;
  }
  if (code >= 400 && code < 500 && code != 408 && code != 429) {
    // 422 & co : la mesure elle-même est invalide, la renvoyer ne servirait à rien.
    Serial.printf("[http] %d: mesure seq=%lu rejetée définitivement, abandonnée\n", code, (unsigned long)s.seq);
    return 1;
  }
  Serial.printf("[http] échec (code=%d), nouvel essai plus tard\n", code);
  return 0;
}

static void flushBuffer() {
  if (WiFi.status() != WL_CONNECTED || ringCount == 0) return;
  if ((int32_t)(millis() - nextSendAllowedMs) < 0) return;  // temporisation après échec

  for (int n = 0; n < MAX_SEND_PER_LOOP && ringCount > 0; n++) {
    if (sendSample(ringFront()) == 1) {
      ringPop();
    } else {
      // Backoff exponentiel plafonné à 30 s.
      if (sendFailures < 5) sendFailures++;
      uint32_t wait = min<uint32_t>(30000UL, 1000UL << sendFailures);
      nextSendAllowedMs = millis() + wait;
      return;
    }
  }
}

// ------------------------------------------------------------------- setup
void setup() {
  Serial.begin(115200);
  delay(200);
  Serial.println(F("\n=== Battery monitor ==="));

  Wire.begin(PIN_SDA, PIN_SCL);
  inaOk = initIna();
  Serial.println(inaOk ? F("[sensor] INA219 OK") : F("[sensor] INA219 ABSENT (nouvel essai périodique)"));

  tempSensor.begin();
  tempOk = tempSensor.getDeviceCount() > 0;
  if (tempOk) tempSensor.setResolution(12);
  Serial.println(tempOk ? F("[sensor] DS18B20 OK") : F("[sensor] DS18B20 ABSENT (température omise)"));

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  lastWifiAttemptMs = millis();
  lastOnlineMs = millis();
}

// -------------------------------------------------------------------- loop
void loop() {
  uint32_t now = millis();

  wifiService();

  // Un capteur absent au démarrage (câble mal enfiché) ne doit pas être définitif.
  if ((!inaOk || !tempOk) && now - lastInaRetryMs >= 5000UL) {
    lastInaRetryMs = now;  // minuteur de ré-essai commun aux deux capteurs
    if (!inaOk) {
      inaOk = initIna();
      if (inaOk) Serial.println(F("[sensor] INA219 détecté"));
    }
    if (!tempOk) {
      tempSensor.begin();
      tempOk = tempSensor.getDeviceCount() > 0;
      if (tempOk) {
        tempSensor.setResolution(12);
        Serial.println(F("[sensor] DS18B20 détecté"));
      }
    }
  }

  if (now - lastSampleMs >= SAMPLE_PERIOD_MS) {
    lastSampleMs = now;
    Sample s;
    if (readSample(s)) {
      ringPush(s);
      Serial.printf("[sample] seq=%lu V=%.3f I=%s T=%s | tampon=%u perdues=%lu\n",
                    (unsigned long)s.seq, s.voltage,
                    s.hasCurrent ? String(s.current, 3).c_str() : "n/a",
                    s.hasTemperature ? String(s.temperature, 1).c_str() : "n/a",
                    (unsigned)ringCount, (unsigned long)droppedOverflow);
    }
  }

  flushBuffer();
  delay(10);
}

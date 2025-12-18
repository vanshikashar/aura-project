# src/utils/mqtt_client.py

import json
import threading
import time
import paho.mqtt.client as mqtt


class AuraMQTTClient:
    """
    Simple MQTT client for AURA.
    Publishes a JSON payload on topic 'aura/summary':

    {
      "eye":   { ... },
      "face":  { ... },
      "voice": { ... }
    }
    """

    def __init__(self, host: str = "localhost", port: int = 1883, topic: str = "aura/summary"):
        self.host = host
        self.port = port
        self.topic = topic

        # Use newer callback API version if needed by your paho-mqtt version
        try:
            self.client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
        except Exception:
            # fallback for older paho-mqtt versions
            self.client = mqtt.Client()

        self.client.on_connect = self.on_connect
        self.client.on_disconnect = self.on_disconnect

        self._connected = False

        print(f"Trying to connect to MQTT broker at {self.host}:{self.port}...")
        try:
            self.client.connect(self.host, self.port, keepalive=60)
            self.client.loop_start()
        except Exception as e:
            print(f"❌ MQTT connect error: {e}")

    # ---------- Callbacks ----------

    def on_connect(self, client, userdata, flags, reason_code, properties=None):
        if reason_code == 0:
            self._connected = True
            print("✅ Connected to MQTT broker")
        else:
            print(f"⚠ MQTT connection failed with code {reason_code}")

    def on_disconnect(self, client, userdata, reason_code, properties=None):
        self._connected = False
        print("⚠ Disconnected from MQTT broker")

    # ---------- Publish helpers ----------

    def publish_status(self, eye: dict, face: dict, voice: dict):
        """
        Publish combined status to MQTT as JSON.
        Structure MUST match Node-RED flow:
          payload.eye, payload.face, payload.voice
        """
        eye = eye or {}
        face = face or {}
        voice = voice or {}

        payload = {
            "eye": eye,
            "face": face,
            "voice": voice,
        }

        try:
            payload_str = json.dumps(payload, ensure_ascii=False)
        except Exception as e:
            print(f"❌ Failed to encode MQTT JSON: {e}")
            return

        # Even if not connected, paho will queue a bit.
        try:
            self.client.publish(self.topic, payload_str, qos=0, retain=False)
            # Uncomment if you want to see payload in terminal:
            # print(f"[MQTT] Published: {payload_str}")
        except Exception as e:
            print(f"❌ MQTT publish error: {e}")

    def stop(self):
        """Cleanly stop MQTT client."""
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass

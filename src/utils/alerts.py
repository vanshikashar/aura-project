# src/utils/alerts.py

import time
from typing import Dict, Any

try:
    from plyer import notification
except Exception:
    notification = None  # plyer not available on some systems


# --------- Simple settings (no import from config) ---------

# If you want to turn desktop notifications off, just set this to False
USE_DESKTOP_NOTIFICATIONS = True

# Minimum time gap between two identical alerts (seconds)
ALERT_MIN_INTERVAL_SECONDS = 15

# Global flag toggled by the dashboard on start/stop
ALERTS_ENABLED = True

# For de-bouncing
_last_alert_text: str = ""
_last_alert_time: float = 0.0


# ---------- Public control API (used by main_dashboard) ----------

def set_alerts_enabled(enabled: bool):
    """Turn alerts on/off from outside (main_dashboard)."""
    global ALERTS_ENABLED
    ALERTS_ENABLED = enabled


def shutdown_alerts():
    """Called when dashboard stops to avoid alerts firing after exit."""
    global ALERTS_ENABLED
    ALERTS_ENABLED = False


# ---------- Helpers ----------

def _send_desktop_notification(title: str, message: str):
    if not ALERTS_ENABLED:
        return
    if not USE_DESKTOP_NOTIFICATIONS:
        return
    if notification is None:
        return

    try:
        notification.notify(
            title=title,
            message=message,
            timeout=5,
        )
    except Exception:
        # Don't let notification errors crash the app
        pass


# ---------- Main alert builder ----------

def awareness_alerts(
    eye_info: Dict[str, Any],
    face_info: Dict[str, Any],
    voice_info: Dict[str, Any],
    emotion_info: Dict[str, Any],
    cornea_info: Dict[str, Any],
    eye_health: Dict[str, Any],
):
    """
    Build a natural-language alert + precaution message from metrics
    and trigger desktop notification (no TTS).

    Called once per frame from main_dashboard.
    """

    global _last_alert_text, _last_alert_time

    if not ALERTS_ENABLED:
        return

    alerts = []
    precautions = []

    blink_rate = float(eye_info.get("blink_rate", 0) or 0)
    distance_status = face_info.get("distance_status", "unknown")
    voice_stress = voice_info.get("voice_stress", "unknown")
    emotion = emotion_info.get("emotion", "neutral")
    pupil_state = cornea_info.get("pupil_state", "normal")
    alignment_status = cornea_info.get("alignment_status", "centered")
    eye_health_level = eye_health.get("eye_health_level", "Good")

    # --- Blink / dryness ---
    if 0 < blink_rate < 8:
        alerts.append("Low blink rate detected, possible eye dryness.")
        precautions.append("Follow the 20–20–20 rule and blink more frequently.")
    elif blink_rate > 25:
        precautions.append("Frequent blinking detected. Take a short break if eyes feel irritated.")

    # --- Screen distance ---
    if distance_status == "too_close":
        alerts.append("You are sitting too close to the screen.")
        precautions.append("Move back and maintain at least 40–50 cm distance from the monitor.")
    elif distance_status == "too_far":
        precautions.append("You seem far from the screen, adjust your chair so posture is comfortable.")

    # --- Voice stress ---
    if voice_stress == "stressed":
        alerts.append("High voice stress level detected.")
        precautions.append("Relax your shoulders, breathe slowly, and speak more gently.")

    # --- Emotion ---
    if emotion in ("sad", "angry", "tired"):
        precautions.append("You seem emotionally tense. Consider a short break or stretching for one minute.")

    # --- Pupil / alignment ---
    if pupil_state == "dilated":
        precautions.append("Pupil dilation suggests high load or strong brightness. Reduce screen brightness if possible.")
    elif pupil_state == "constricted":
        precautions.append("Pupil constriction detected. Ensure the room is not too bright.")

    if alignment_status != "centered":
        precautions.append("Eye alignment is off-centre. Adjust your sitting position or screen angle.")

    # --- Overall eye health ---
    if eye_health_level == "High strain":
        alerts.append("High eye strain level detected.")
        precautions.append("Rest your eyes for a few minutes and look into the distance.")
    elif eye_health_level == "Critical":
        alerts.append("Critical eye strain level detected.")
        precautions.append("Stop using the screen for at least five minutes and hydrate yourself.")

    # If we have no alerts, do nothing
    if not alerts:
        return

    alert_text = " ".join(alerts)
    precaution_text = " ".join(precautions)
    full_text = alert_text if not precaution_text else f"{alert_text} {precaution_text}"

    # De-bounce: don't repeat same message too frequently
    now = time.time()
    if (
        full_text == _last_alert_text
        and (now - _last_alert_time) < ALERT_MIN_INTERVAL_SECONDS
    ):
        return

    _last_alert_text = full_text
    _last_alert_time = now

    _send_desktop_notification("AURA Alert", full_text)

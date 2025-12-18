# src/dashboard/main_dashboard.py

import cv2

from utils.config import (
    FRAME_WIDTH,
    FRAME_HEIGHT,
    FACE_TOO_CLOSE_WIDTH,
    FACE_TOO_FAR_WIDTH,
    CAMERA_INDEX,  # make sure this exists in config.py
)
from detection.voice_detection import VoiceMonitor
from detection.eye_mediapipe import MediapipeEyeTracker
from utils.helpers import append_metrics_to_csv, log_event
from utils.mqtt_client import AuraMQTTClient
from utils.alerts import awareness_alerts, set_alerts_enabled, shutdown_alerts


def infer_emotion(eye_info: dict, face_info: dict, voice_info: dict) -> dict:
    """
    Lightweight rule-based emotion estimator.
    Uses voice_stress, blink_rate, distance_status to infer:
      neutral / happy / tired / angry / sad
    Returns:
      { 'emotion': str, 'score': float (0..1) }
    """
    blink_rate = float(eye_info.get("blink_rate", 15) or 15)
    stress = voice_info.get("voice_stress", "unknown")
    distance = face_info.get("distance_status", "unknown")

    # base scores
    scores = {
        "neutral": 0.5,
        "happy": 0.5,
        "tired": 0.5,
        "angry": 0.5,
        "sad": 0.5,
    }

    # Voice stress influence
    if stress == "stressed":
        scores["angry"] += 0.3
        scores["tired"] += 0.1
    elif stress == "calm":
        scores["happy"] += 0.2
        scores["neutral"] += 0.1

    # Blink rate influence
    if 10 <= blink_rate <= 20:
        scores["happy"] += 0.1
        scores["neutral"] += 0.1
    elif 0 < blink_rate < 8:
        scores["tired"] += 0.25
        scores["sad"] += 0.2
    elif blink_rate > 22:
        scores["angry"] += 0.1
        scores["tired"] += 0.1

    # Distance influence
    if distance == "too_close":
        scores["tired"] += 0.2
        scores["sad"] += 0.1
    elif distance == "too_far":
        scores["neutral"] += 0.05

    # Pick best emotion
    emotion = max(scores, key=scores.get)
    score = max(min(scores[emotion], 1.0), 0.0)

    return {"emotion": emotion, "score": score}


def assess_eye_health(eye_info: dict, face_info: dict, cornea_info: dict) -> dict:
    """
    Combine blink rate, distance, pupil state and alignment into an eye health score.
    Score: 0–100 (100 = very good)
    Level: 'Good', 'Moderate strain', 'High strain', 'Critical'
    """

    blink_rate = float(eye_info.get("blink_rate", 15) or 15)
    distance = face_info.get("distance_status", "unknown")
    pupil_state = cornea_info.get("pupil_state", "normal")
    alignment_status = cornea_info.get("alignment_status", "centered")

    score = 100
    notes = []

    # Blink / dryness
    if 0 < blink_rate < 8:
        score -= 25
        notes.append("Low blink rate → risk of dryness and eye strain.")
    elif blink_rate < 12:
        score -= 10
        notes.append("Slightly low blink rate → possible mild strain.")
    elif blink_rate > 25:
        score -= 5
        notes.append("Very frequent blinking → possible irritation or fatigue.")

    # Distance
    if distance == "too_close":
        score -= 20
        notes.append("Too close to screen → high strain on retina and ciliary muscles.")
    elif distance == "too_far":
        score -= 5
        notes.append("Slightly far → may cause leaning forward / bad posture.")

    # Pupil / cornea
    if pupil_state == "dilated":
        score -= 15
        notes.append("Pupil dilation → high cognitive load or strong screen brightness.")
    elif pupil_state == "constricted":
        score -= 5
        notes.append("Pupil constriction → possible over-bright environment.")

    if alignment_status != "centered":
        score -= 10
        notes.append("Eye alignment off-center → potential posture / viewing angle issue.")

    # Clamp score
    score = max(0, min(100, score))

    if score >= 80:
        level = "Good"
    elif score >= 60:
        level = "Moderate strain"
    elif score >= 40:
        level = "High strain"
    else:
        level = "Critical"

    if not notes:
        notes.append("Healthy viewing conditions. Keep following current posture and blink pattern.")

    summary = " ".join(notes)

    return {
        "eye_health_score": score,
        "eye_health_level": level,
        "eye_health_summary": summary,
    }


def draw_dashboard(frame, eye_info, face_info, voice_info, emotion_info, cornea_info, eye_health):
    h, w = frame.shape[:2]

    # Bottom background bar (HUD area)
    cv2.rectangle(frame, (0, h - 160), (w, h), (30, 30, 30), -1)

    # Eye info
    cv2.putText(
        frame,
        f"Eye: {eye_info['eye_status']} | Blinks/min: {eye_info['blink_rate']:.0f}",
        (10, h - 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )

    # Face distance info
    face_present_text = "Yes" if face_info["face_present"] else "No"
    cv2.putText(
        frame,
        f"Face present: {face_present_text}  Dist: {face_info['distance_status']}",
        (10, h - 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )

    # Voice info
    voice_rms = voice_info["voice_rms"]
    voice_stress = voice_info["voice_stress"]
    cv2.putText(
        frame,
        f"Voice: {voice_stress}  RMS={voice_rms:.3f}",
        (10, h - 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )

    # Emotion info
    cv2.putText(
        frame,
        f"Emotion: {emotion_info['emotion']} ({emotion_info['score']:.2f})",
        (10, h - 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 255),
        2,
    )

    # Eye health summary (short)
    cv2.putText(
        frame,
        f"Eye Health: {eye_health['eye_health_level']} (Score: {eye_health['eye_health_score']:.0f})",
        (10, h - 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 200, 255),
        2,
    )

    # Right side: pupil & alignment
    txt = f"Pupil: {cornea_info['pupil_state']}  ratio={cornea_info['pupil_ratio']:.2f}"
    cv2.putText(
        frame,
        txt,
        (int(w * 0.55), h - 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        2,
    )
    txt2 = f"Alignment: {cornea_info['alignment_status']} (offset={cornea_info['alignment_offset']:.2f})"
    cv2.putText(
        frame,
        txt2,
        (int(w * 0.55), h - 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        2,
    )

    # Short hint based on eye health level
    short_hint = "Follow 20-20-20 rule."
    if eye_health["eye_health_level"] == "High strain":
        short_hint = "High strain: blink more & sit back."
    elif eye_health["eye_health_level"] == "Critical":
        short_hint = "Critical: take a 5-min break now."

    cv2.putText(
        frame,
        short_hint,
        (int(w * 0.55), h - 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 200, 255),
        2,
    )

    return frame


def open_camera_safely():
    """
    Try external webcams first (1,2,3), then CAMERA_INDEX, then 0.
    Uses CAP_DSHOW backend on Windows and verifies that we can read at least one frame.
    """
    tried = set()

    # Build list of indices to try (prefer external cameras)
    indices = [1, 2, 3]

    # Add configured camera index if present
    if CAMERA_INDEX is not None and CAMERA_INDEX >= 0:
        indices.append(CAMERA_INDEX)

    # Finally, fallback to 0 (usually laptop internal cam)
    indices.append(0)

    print("🔍 Searching for available camera...")

    for idx in indices:
        if idx in tried:
            continue
        tried.add(idx)

        print(f"Trying camera index {idx} with CAP_DSHOW...")
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)

        if not cap.isOpened():
            print(f"  ❌ Could not open camera index {idx}")
            cap.release()
            continue

        # Try to read a test frame
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"  ⚠ Opened camera index {idx} but no frames. Releasing.")
            cap.release()
            continue

        print(f"🎥 Using camera index {idx}")
        return cap

    print("❌ Camera not available. Tried indices:", sorted(tried))
    return None


def main():
    # Enable alerts at start
    set_alerts_enabled(True)

    cap = open_camera_safely()
    if cap is None:
        print("Camera not available. Close other apps using camera or plug webcam properly.")
        return

    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    eye_tracker = MediapipeEyeTracker()
    voice_monitor = VoiceMonitor()
    voice_monitor.start()
    mqtt_client = AuraMQTTClient()

    log_event("Dashboard started")

    window_name = "AURA Dashboard"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1200, 750)

    print("AURA Dashboard (Mediapipe + MQTT + Alerts). Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Camera read failed. Exiting.")
                break

            frame = cv2.flip(frame, 1)

            # Eye + cornea/pupil + partial face info from Mediapipe
            eye_info, cornea_info, face_partial, frame = eye_tracker.process_frame(frame)

            # Face distance using face box width
            face_info = {
                "face_present": face_partial["face_box"] is not None,
                "distance_status": "unknown",
            }
            if face_partial["face_box"] is not None:
                x_min, y_min, x_max, y_max = face_partial["face_box"]
                w_face = x_max - x_min
                if w_face > FACE_TOO_CLOSE_WIDTH:
                    face_info["distance_status"] = "too_close"
                elif w_face < FACE_TOO_FAR_WIDTH:
                    face_info["distance_status"] = "too_far"
                else:
                    face_info["distance_status"] = "ok"

            # Voice stress
            voice_info = voice_monitor.get_status()

            # Emotion (rule-based from eye/face/voice)
            emotion_info = infer_emotion(eye_info, face_info, voice_info)

            # Eye health (retina/pupil/cornea/posture combined)
            eye_health = assess_eye_health(eye_info, face_info, cornea_info)

            # Log basic metrics (for CSV)
            append_metrics_to_csv(eye_info, face_info, voice_info)

            # MQTT publish – include eye health in eye payload
            payload_eye = {
                **eye_info,
                **cornea_info,
                "eye_health_score": eye_health["eye_health_score"],
                "eye_health_level": eye_health["eye_health_level"],
                "eye_health_summary": eye_health["eye_health_summary"],
            }
            payload_face = {
                **face_info,
                "distance_score": face_partial["distance_score"],
            }
            mqtt_client.publish_status(
                payload_eye,
                payload_face,
                {
                    **voice_info,
                    "emotion": emotion_info["emotion"],
                    "emotion_score": emotion_info["score"],
                },
            )

            # Desktop alerts (no TTS)
            awareness_alerts(
                eye_info,
                face_info,
                voice_info,
                emotion_info,
                cornea_info,
                eye_health,
            )

            # Title + HUD overlay
            cv2.putText(
                frame,
                "AURA - Real-time Awareness & User Response Analyzer",
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

            frame = draw_dashboard(
                frame, eye_info, face_info, voice_info, emotion_info, cornea_info, eye_health
            )

            cv2.imshow(window_name, frame)

            # Press 'q' to close
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        # Clean shutdown
        try:
            cap.release()
        except Exception:
            pass

        try:
            voice_monitor.stop()
        except Exception:
            pass

        try:
            mqtt_client.stop()
        except Exception:
            pass

        shutdown_alerts()
        cv2.destroyAllWindows()
        log_event("Dashboard stopped")


if __name__ == "__main__":
    main()

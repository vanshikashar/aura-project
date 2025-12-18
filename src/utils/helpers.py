# src/utils/helpers.py

import os
import csv
import time
from datetime import datetime

from .config import LOG_DIR, DATA_LOG_CSV, EVENTS_LOG_TXT


def ensure_log_files_exist():
    """Create logs directory and log files with header if they don't exist."""
    os.makedirs(LOG_DIR, exist_ok=True)

    if not os.path.exists(DATA_LOG_CSV):
        with open(DATA_LOG_CSV, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp",
                "eye_status",
                "blink_rate",
                "face_present",
                "distance_status",
                "voice_rms",
                "voice_stress",
            ])

    if not os.path.exists(EVENTS_LOG_TXT):
        open(EVENTS_LOG_TXT, "a", encoding="utf-8").close()


def append_metrics_to_csv(eye_info, face_info, voice_info):
    """Append one row of metrics to CSV log."""
    ensure_log_files_exist()
    ts = datetime.now().isoformat(timespec="seconds")

    row = [
        ts,
        eye_info.get("eye_status", "unknown"),
        eye_info.get("blink_rate", 0.0),
        face_info.get("face_present", False),
        face_info.get("distance_status", "unknown"),
        voice_info.get("voice_rms", 0.0),
        voice_info.get("voice_stress", "unknown"),
    ]

    with open(DATA_LOG_CSV, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def log_event(message: str):
    """Write a human-readable event to events_log.txt with timestamp."""
    ensure_log_files_exist()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(EVENTS_LOG_TXT, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {message}\n")

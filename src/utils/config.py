# src/utils/config.py

import os

# ---------------- Camera selection -----------------
# Preferred camera index for your EXTERNAL webcam.
# Try 1 first. If it fails, the code will automatically
# try [1, 2, 3, 0] in that order.
CAMERA_INDEX = 1          # <== change to 2 if your webcam is at index 2

# Desired frame size
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ---------------- Eye / Blink (Mediapipe) ----------

EAR_THRESHOLD = 0.23          # EAR below this => eye considered closed
EAR_CONSEC_FRAMES = 3         # frames required for blink

# ---------------- Face distance (pixels) -----------

FACE_TOO_CLOSE_WIDTH = 260    # > this => too close
FACE_TOO_FAR_WIDTH = 120      # < this => too far

# ---------------- Voice stress ---------------------

VOICE_RMS_CALM = 0.02         # below => calm
VOICE_RMS_STRESS = 0.04       # above => stressed

# ---------------- Cornea / Pupil -------------------
# Heuristic thresholds based on iris size & offset

PUPIL_DILATION_HIGH = 1.15    # > this *baseline* => dilated
PUPIL_DILATION_LOW = 0.85     # < this *baseline* => constricted
ALIGNMENT_TOLERANCE = 0.10    # normalized horizontal offset

# ---------------- Paths for logs -------------------

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
LOG_DIR = os.path.join(BASE_DIR, "logs")
DATA_LOG_CSV = os.path.join(LOG_DIR, "data_log.csv")
EVENTS_LOG_TXT = os.path.join(LOG_DIR, "events_log.txt")

# Make sure logs dir exists
os.makedirs(LOG_DIR, exist_ok=True)

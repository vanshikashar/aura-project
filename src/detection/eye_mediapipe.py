# src/detection/eye_mediapipe.py

import cv2
import time
import numpy as np
import mediapipe as mp

from utils.config import (
    FRAME_WIDTH,
    FRAME_HEIGHT,
    EAR_THRESHOLD,
    EAR_CONSEC_FRAMES,
    PUPIL_DILATION_HIGH,
    PUPIL_DILATION_LOW,
    ALIGNMENT_TOLERANCE,
)

mp_face_mesh = mp.solutions.face_mesh

# Landmarks: Mediapipe FaceMesh indices for eyes + iris
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [263, 387, 385, 362, 380, 373]
LEFT_IRIS_IDX = [468, 469, 470, 471]
RIGHT_IRIS_IDX = [473, 474, 475, 476]


def eye_aspect_ratio(eye_points):
    p2_p6 = np.linalg.norm(eye_points[1] - eye_points[5])
    p3_p5 = np.linalg.norm(eye_points[2] - eye_points[4])
    p1_p4 = np.linalg.norm(eye_points[0] - eye_points[3])
    ear = (p2_p6 + p3_p5) / (2.0 * p1_p4)
    return ear


def iris_center_and_radius(iris_points):
    center = iris_points.mean(axis=0)
    radii = np.linalg.norm(iris_points - center, axis=1)
    return center, radii.mean()


class MediapipeEyeTracker:
    """
    Provides:
    - Real-time blink detection (EAR)
    - Eye open/closed status
    - Cornea–pupil alignment (left/right)
    - Pupil dilation / constriction (ratio vs baseline)
    - Approximate face distance (partial info)
    """

    def __init__(self):
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.blink_count = 0
        self.frame_counter = 0
        self.blinks_last_minute = []

        # baseline iris radius (for dilation vs constriction)
        self.baseline_radius = None

    def process_frame(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)

        # Default metrics
        eye_info = {
            "eye_status": "no_face",
            "blink_rate": 0.0,
        }
        cornea_info = {
            "alignment_status": "unknown",
            "alignment_offset": 0.0,
            "pupil_state": "unknown",
            "pupil_ratio": 1.0,
        }
        face_info_partial = {
            "distance_score": 0.0,  # 0..1 approximate
            "face_box": None,      # (x_min, y_min, x_max, y_max)
        }

        if not results.multi_face_landmarks:
            return eye_info, cornea_info, face_info_partial, frame

        face_landmarks = results.multi_face_landmarks[0]
        pts = np.array([(lm.x * w, lm.y * h) for lm in face_landmarks.landmark])

        # ----- Eye + blink -----
        left_eye = pts[LEFT_EYE_IDX]
        right_eye = pts[RIGHT_EYE_IDX]
        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0

        if ear < EAR_THRESHOLD:
            self.frame_counter += 1
            eye_info["eye_status"] = "closed"
        else:
            if self.frame_counter >= EAR_CONSEC_FRAMES:
                self.blink_count += 1
                self.blinks_last_minute.append(time.time())
            self.frame_counter = 0
            eye_info["eye_status"] = "open"

        now = time.time()
        self.blinks_last_minute = [t for t in self.blinks_last_minute if now - t <= 60]
        eye_info["blink_rate"] = float(len(self.blinks_last_minute))

        # Draw eyes
        for (x, y) in left_eye.astype(int):
            cv2.circle(frame, (x, y), 2, (255, 0, 0), -1)
        for (x, y) in right_eye.astype(int):
            cv2.circle(frame, (x, y), 2, (255, 0, 0), -1)

        # ----- Iris / Pupil metrics -----
        left_iris = pts[LEFT_IRIS_IDX]
        right_iris = pts[RIGHT_IRIS_IDX]

        left_center, left_radius = iris_center_and_radius(left_iris)
        right_center, right_radius = iris_center_and_radius(right_iris)

        iris_radius = (left_radius + right_radius) / 2.0

        if self.baseline_radius is None:
            self.baseline_radius = iris_radius

        pupil_ratio = iris_radius / self.baseline_radius if self.baseline_radius else 1.0
        cornea_info["pupil_ratio"] = float(pupil_ratio)

        if pupil_ratio > PUPIL_DILATION_HIGH:
            cornea_info["pupil_state"] = "dilated"
        elif pupil_ratio < PUPIL_DILATION_LOW:
            cornea_info["pupil_state"] = "constricted"
        else:
            cornea_info["pupil_state"] = "normal"

        # alignment: compare iris center to eye center horizontally
        left_eye_center = left_eye.mean(axis=0)
        right_eye_center = right_eye.mean(axis=0)
        left_offset = (left_center[0] - left_eye_center[0]) / max(
            np.linalg.norm(left_eye[0] - left_eye[3]), 1e-6
        )
        right_offset = (right_center[0] - right_eye_center[0]) / max(
            np.linalg.norm(right_eye[0] - right_eye[3]), 1e-6
        )
        offset = (left_offset + right_offset) / 2.0
        cornea_info["alignment_offset"] = float(offset)

        if abs(offset) < ALIGNMENT_TOLERANCE:
            cornea_info["alignment_status"] = "aligned"
        elif offset < 0:
            cornea_info["alignment_status"] = "looking_left"
        else:
            cornea_info["alignment_status"] = "looking_right"

        # Draw iris centers
        for c in [left_center, right_center]:
            cv2.circle(frame, tuple(c.astype(int)), 2, (0, 255, 255), -1)

        # ----- Face distance estimation (bounding box) -----
        x_coords = pts[:, 0]
        y_coords = pts[:, 1]
        x_min, x_max = int(x_coords.min()), int(x_coords.max())
        y_min, y_max = int(y_coords.min()), int(y_coords.max())
        face_info_partial["face_box"] = (x_min, y_min, x_max, y_max)

        # distance_score ~ normalized face height (bigger = closer)
        face_height = y_max - y_min
        distance_score = min(max(face_height / h, 0.0), 1.0)
        face_info_partial["distance_score"] = float(distance_score)

        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        return eye_info, cornea_info, face_info_partial, frame


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    tracker = MediapipeEyeTracker()
    print("Mediapipe eye tracking test. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)

            eye_info, cornea_info, face_info_partial, frame = tracker.process_frame(frame)

            cv2.putText(frame, f"Eye: {eye_info['eye_status']}  Blinks/min: {eye_info['blink_rate']:.0f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Pupil: {cornea_info['pupil_state']}  ratio={cornea_info['pupil_ratio']:.2f}",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, f"Align: {cornea_info['alignment_status']} ({cornea_info['alignment_offset']:.2f})",
                        (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow("Mediapipe Eye Tracker", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
